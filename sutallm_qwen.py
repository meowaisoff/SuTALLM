import os
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
import warnings
import re

warnings.filterwarnings('ignore')


# ============================================
# GPU SETUP
# ============================================
def setup_device():
    print("=" * 50)
    print("GPU SETUP")
    print("=" * 50)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version (PyTorch): {torch.version.cuda}")
        print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    else:
        device = torch.device("cpu")
        print("⚠ GPU not detected by PyTorch!")
        print("  Please run: pip uninstall torch")
        print("  Then: pip install torch --index-url https://download.pytorch.org/whl/cu124")
        import subprocess
        try:
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
            if 'RTX 4090' in result.stdout:
                print("  ✓ RTX 4090 detected by nvidia-smi but not by PyTorch")
                print("  → Reinstall PyTorch with CUDA support as shown above")
        except:
            pass
    return device


device = setup_device()


# ============================================
# LOAD DATA WITH ENCODING HANDLING & LABEL VALIDATION
# ============================================
def load_data(csv_path):
    print("\n" + "=" * 50)
    print("LOADING DATASET")
    print("=" * 50)

    encodings = ['utf-8', 'utf-8-sig', 'latin1', 'cp1252', 'iso-8859-1', 'cp850']
    df = None

    for encoding in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            print(f"✓ Loaded with encoding: {encoding}")
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"  Error with {encoding}: {e}")
            continue

    if df is None:
        df = pd.read_csv(csv_path, encoding='utf-8', errors='ignore')
        print("⚠ Loaded with utf-8 (ignoring errors)")

    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"  First few rows:\n{df.head()}")

    # Find text column
    text_col = None
    for col in df.columns:
        col_lower = col.lower()
        if col_lower in ['comment text', 'text', 'comment', 'content', 'message']:
            text_col = col
            break
    if text_col is None:
        text_col = df.columns[0]

    # Find label column
    label_col = None
    for col in df.columns:
        col_lower = col.lower()
        if col_lower in ['label', 'class', 'risk', 'severity', 'category']:
            label_col = col
            break
    if label_col is None:
        label_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    texts = df[text_col].astype(str).tolist()
    raw_labels = df[label_col].tolist()

    print(f"\n  Text column: '{text_col}'")
    print(f"  Label column: '{label_col}'")
    print(f"  Unique raw labels: {sorted(set(raw_labels), key=str)}")

    # Map labels to integers with VALIDATION
    mapped_labels = []
    invalid_labels = []
    for idx, l in enumerate(raw_labels):
        l_str = str(l).lower().strip()
        mapped = None

        if any(x in l_str for x in ['no risk', 'norisk', 'non-risk', '0', 'neutral']):
            mapped = 0
        elif any(x in l_str for x in ['low risk', 'lowrisk', '1', 'mild']):
            mapped = 1
        elif any(x in l_str for x in ['moderate risk', 'moderaterisk', '2', 'medium']):
            mapped = 2
        elif any(x in l_str for x in ['high risk', 'highrisk', '3', 'severe', 'threat']):
            mapped = 3
        else:
            mapped = 0
            invalid_labels.append((idx, l, l_str))

        mapped_labels.append(mapped)

    # DEBUG: Report any invalid labels found
    if invalid_labels:
        print(f"\n  ⚠ WARNING: {len(invalid_labels)} labels could not be mapped and were set to 0:")
        for idx, original, processed in invalid_labels[:10]:
            print(f"    Row {idx}: '{original}' → processed as '{processed}'")
        if len(invalid_labels) > 10:
            print(f"    ... and {len(invalid_labels) - 10} more")

    # CRITICAL: Validate all labels are in valid range [0, 3]
    unique_labels = set(mapped_labels)
    print(f"\n  Mapped unique labels: {sorted(unique_labels)}")

    if not all(0 <= lab <= 3 for lab in unique_labels):
        raise ValueError(
            f"INVALID LABELS DETECTED: {unique_labels}. All labels must be in [0, 3] for 4-class classification!")

    # Final validation
    assert all(isinstance(l, int) and 0 <= l <= 3 for l in mapped_labels), "Label validation failed!"

    return texts, mapped_labels


# ============================================
# TASK INSTRUCTION TEMPLATE
# ============================================
SYSTEM_PROMPT = """You are a violence risk severity classifier. Classify the text into:
0 - No risk: Neutral content
1 - Low risk: Mild insults, offensive language
2 - Moderate risk: Aggressive intent, intimidation
3 - High risk: Explicit violent threats

Respond with ONLY the number (0, 1, 2, or 3)."""


def create_instruction_prompt(text):
    return f"[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<<</SYS>>\n\nText: \"{text}\"\n\nClassify: [/INST]"


# ============================================
# DATASET CLASS
# ============================================
class ViolenceRiskDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        prompt = create_instruction_prompt(self.texts[idx])
        encoding = self.tokenizer(
            prompt,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors=None
        )
        return {
            'input_ids': torch.tensor(encoding['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(encoding['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ============================================
# QWEN MODEL LOADING
# ============================================
from modelscope import snapshot_download


def check_model_exists(model_id, cache_dir="./modelscope_cache"):
    model_path = os.path.join(cache_dir, model_id.replace('/', os.sep))
    required_files = ["config.json", "tokenizer.json", "tokenizer_config.json"]

    if os.path.exists(model_path):
        existing_files = os.listdir(model_path)
        missing_files = [f for f in required_files if f not in existing_files]
        weight_files = [f for f in existing_files if f.endswith('.safetensors') or f.endswith('.bin')]

        if not missing_files and weight_files:
            print(f"✓ Cached model found at: {model_path}")
            print(f"  Found {len(weight_files)} weight files")
            return model_path
        else:
            print(f"⚠ Cached directory exists but incomplete")
            return None
    else:
        print(f"✗ No cached model found at: {model_path}")
        return None


def load_qwen_model(force_redownload=False):
    print("\n" + "=" * 50)
    print("LOADING QWEN MODEL")
    print("=" * 50)

    model_id = "qwen/Qwen2.5-7B-Instruct"
    cache_dir = "./modelscope_cache"
    cached_path = check_model_exists(model_id, cache_dir) if not force_redownload else None

    if cached_path and not force_redownload:
        model_dir = cached_path
        print("✓ Using cached model weights (no download)")
    else:
        if force_redownload:
            print("⚠ Force re-download enabled...")
        else:
            print("📥 Downloading model (this happens ONLY ONCE)...")
        model_dir = snapshot_download(model_id, cache_dir=cache_dir, revision='master')
        print(f"✓ Download complete! Model cached at: {model_dir}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    print("Loading model weights...")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

    print("✓ Model loaded successfully!")
    if torch.cuda.is_available():
        print(f"  Running on GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    else:
        print("  Running on CPU (this will be very slow!)")

    return model, tokenizer


# ============================================
# LORA SETUP
# ============================================
def setup_lora_model(model):
    print("\n" + "=" * 50)
    print("SETTING UP LoRA")
    print("=" * 50)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if torch.cuda.is_available():
        model = model.to('cuda')
        print("✓ Model moved to GPU")

    return model


# ============================================
# SEVERITY-AWARE LOSS (FIXED FOR DTYPE MISMATCH)
# ============================================
def severity_aware_loss(logits, labels, num_classes=4, gamma=2.0, lambda_param=0.5):
    """
    Severity-Aware Loss with explicit bounds checking and dtype consistency.
    """
    batch_size = logits.size(0)

    # CRITICAL FIX: Clamp labels to valid range [0, num_classes-1]
    labels_clamped = torch.clamp(labels, 0, num_classes - 1)

    # Check if any labels were invalid (for debugging)
    if not torch.equal(labels, labels_clamped):
        invalid_mask = labels != labels_clamped
        invalid_count = invalid_mask.sum().item()
        print(f"  ⚠ WARNING: {invalid_count} labels out of bounds detected and clamped!")
        print(f"    Invalid values: {labels[invalid_mask].tolist()}")

    # FIX 1: Compute class weights with matching dtype
    unique, counts = torch.unique(labels_clamped, return_counts=True)

    # Create weights tensor with same dtype as logits (bfloat16)
    class_weights = torch.zeros(num_classes, device=logits.device, dtype=logits.dtype)

    # FIX 2: Cast the computed weights to match class_weights dtype before assignment
    # counts.float() produces float32, but class_weights is bfloat16
    computed_weights = (1.0 / counts.float()).to(logits.dtype)
    class_weights[unique] = computed_weights

    weight_per_sample = class_weights[labels_clamped]

    # Cross-entropy loss
    ce_loss = torch.nn.functional.cross_entropy(logits, labels_clamped, reduction='none')

    # Focal loss component
    probs = torch.softmax(logits, dim=-1)

    # SAFE gather with clamped labels
    p_t = probs.gather(1, labels_clamped.unsqueeze(1)).squeeze()
    focal_weight = (1 - p_t) ** gamma

    focal_loss = (weight_per_sample * focal_weight * ce_loss).mean()

    # Severity penalty
    pred_classes = logits.argmax(dim=-1)
    severity_penalty = torch.mean((labels_clamped.float() - pred_classes.float()) ** 2)

    return focal_loss + lambda_param * severity_penalty


# ============================================
# TRAINER CLASS (FIXED)
# ============================================
class SuTALLMTrainer:
    def __init__(self, model, tokenizer, learning_rate=2e-4):
        self.model = model
        self.tokenizer = tokenizer
        self.learning_rate = learning_rate
        self.classifier = None

    def train(self, train_loader, val_loader, epochs=5):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)

        # Initialize classifier with correct dtype
        with torch.no_grad():
            sample_batch = next(iter(train_loader))
            sample_input = sample_batch['input_ids'].to(device)
            sample_output = self.model(input_ids=sample_input)

            hidden_size = sample_output.logits.shape[-1]
            output_dtype = sample_output.logits.dtype

            self.classifier = torch.nn.Linear(hidden_size, 4).to(
                dtype=output_dtype,
                device=device
            )
            print(f"✓ Classifier created with dtype: {self.classifier.weight.dtype}")

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0

            for batch_idx, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                # DEBUG: Check labels before forward pass
                if batch_idx == 0 and epoch == 0:
                    print(f"\n  DEBUG - Batch 0 labels: {labels.tolist()}")
                    print(f"  DEBUG - Label min: {labels.min().item()}, max: {labels.max().item()}")
                    print(f"  DEBUG - Logits shape will be: [{input_ids.size(0)}, 4]")

                optimizer.zero_grad()

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits[:, -1, :]

                class_logits = self.classifier(logits.to(self.classifier.weight.dtype))

                loss = severity_aware_loss(class_logits, labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                if batch_idx % 10 == 0:
                    print(f"  Batch {batch_idx}, Loss: {loss.item():.4f}")

            avg_loss = total_loss / len(train_loader)
            print(f"\nEpoch {epoch + 1}/{epochs}, Avg Loss: {avg_loss:.4f}")

            if val_loader:
                val_acc = self.evaluate(val_loader)
                print(f"Validation Accuracy: {val_acc:.4f}")

                if torch.cuda.is_available():
                    print(f"  GPU Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    def evaluate(self, dataloader):
        self.model.eval()
        predictions = []
        true_labels = []

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits[:, -1, :]

                class_logits = self.classifier(logits.to(self.classifier.weight.dtype))
                preds = class_logits.argmax(dim=-1)

                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())

        return accuracy_score(true_labels, predictions)


# ============================================
# MAIN FUNCTION
# ============================================
def main():
    # Load data
    texts, labels = load_data("MVRD.csv")
    labels = np.array(labels)

    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(texts)}")
    for i, name in enumerate(['No Risk', 'Low Risk', 'Moderate Risk', 'High Risk']):
        print(f"    {name}: {np.sum(labels == i)}")

    # CRITICAL: Double-check label range before splitting
    print(f"\n  Label range check: min={labels.min()}, max={labels.max()}")
    assert labels.min() >= 0 and labels.max() <= 3, f"Labels out of range: [{labels.min()}, {labels.max()}]"

    # Split data
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )

    print(f"\nData Split:")
    print(f"  Train: {len(train_texts)} (labels: {np.unique(train_labels, return_counts=True)})")
    print(f"  Validation: {len(val_texts)} (labels: {np.unique(val_labels, return_counts=True)})")
    print(f"  Test: {len(test_texts)} (labels: {np.unique(test_labels, return_counts=True)})")

    # Load model
    model, tokenizer = load_qwen_model(force_redownload=False)

    # Setup LoRA
    model = setup_lora_model(model)

    # Create dataloaders
    train_dataset = ViolenceRiskDataset(train_texts, train_labels, tokenizer)
    val_dataset = ViolenceRiskDataset(val_texts, val_labels, tokenizer)
    test_dataset = ViolenceRiskDataset(test_texts, test_labels, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    # Train
    print("\n" + "=" * 50)
    print("STARTING FINE-TUNING")
    print("=" * 50)

    trainer = SuTALLMTrainer(model, tokenizer, learning_rate=2e-4)
    trainer.train(train_loader, val_loader, epochs=3)

    # Final evaluation
    print("\n" + "=" * 50)
    print("FINAL EVALUATION")
    print("=" * 50)

    test_acc = trainer.evaluate(test_loader)
    print(f"Test Accuracy: {test_acc:.4f}")

    # Detailed metrics
    trainer.model.eval()
    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels_batch = batch['labels'].to(device)

            outputs = trainer.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits[:, -1, :]

            class_logits = trainer.classifier(logits.to(trainer.classifier.weight.dtype))
            preds = class_logits.argmax(dim=-1)

            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels_batch.cpu().numpy())

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predictions, average='weighted'
    )

    print(f"\nFinal Results (SuTA-LLM on MVRD):")
    print(f"  Accuracy: {test_acc:.4f}")
    print(f"  Weighted Precision: {precision:.4f}")
    print(f"  Weighted Recall: {recall:.4f}")
    print(f"  Weighted F1: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(true_labels, predictions,
                                target_names=['No Risk', 'Low Risk', 'Moderate Risk', 'High Risk']))

    # Save results
    results_df = pd.DataFrame({
        'text': test_texts,
        'true_label': true_labels,
        'predicted_label': predictions
    })
    results_df.to_csv('sutallm_results.csv', index=False)
    print("\n✓ Results saved to sutallm_results.csv")


if __name__ == "__main__":
    main()