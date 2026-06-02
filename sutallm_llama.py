import os
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, get_scheduler
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import warnings
import re
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ============================================
# CHINA CONFIG: ModelScope instead of HuggingFace
# ============================================
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # HF mirror (backup)

MODEL_NAME = "LLM-Research/Llama-3.2-3B-Instruct"  # ModelScope model ID
CACHE_DIR = "./modelscope_cache"
OUTPUT_DIR = "./llama32_mvrd_output"

# Training hyperparameters (STABLE training)
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
WARMUP_RATIO = 0.05
NUM_EPOCHS = 5
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 2

# LoRA config
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

MAX_LENGTH = 512
FOCAL_GAMMA = 2.0
SEVERITY_LAMBDA = 0.5


# ============================================
# GPU SETUP
# ============================================
def setup_device():
    print("=" * 60)
    print("GPU SETUP")
    print("=" * 60)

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
    return device


device = setup_device()


# ============================================
# LOAD DATA
# ============================================
def load_data(csv_path):
    print("\n" + "=" * 60)
    print("LOADING DATASET")
    print("=" * 60)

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

    text_col = None
    for col in df.columns:
        if col.lower() in ['comment text', 'text', 'comment', 'content', 'message']:
            text_col = col
            break
    if text_col is None:
        text_col = df.columns[0]

    label_col = None
    for col in df.columns:
        if col.lower() in ['label', 'class', 'risk', 'severity', 'category']:
            label_col = col
            break
    if label_col is None:
        label_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    texts = df[text_col].astype(str).tolist()
    raw_labels = df[label_col].tolist()

    print(f"  Text column: '{text_col}'")
    print(f"  Label column: '{label_col}'")

    mapped_labels = []
    for l in raw_labels:
        l_str = str(l).lower().strip()
        if any(x in l_str for x in ['no risk', 'norisk', 'non-risk', '0', 'neutral']):
            mapped_labels.append(0)
        elif any(x in l_str for x in ['low risk', 'lowrisk', '1', 'mild']):
            mapped_labels.append(1)
        elif any(x in l_str for x in ['moderate risk', 'moderaterisk', '2', 'medium']):
            mapped_labels.append(2)
        elif any(x in l_str for x in ['high risk', 'highrisk', '3', 'severe', 'threat']):
            mapped_labels.append(3)
        else:
            mapped_labels.append(0)

    return texts, mapped_labels


# ============================================
# LLaMA 3.2 CHAT TEMPLATE
# ============================================
CLASS_NAMES = ['No Risk', 'Low Risk', 'Moderate Risk', 'High Risk']

SYSTEM_PROMPT = """You are a violence risk severity classifier. Analyze the given text and classify it into exactly one of these categories:
0 - No Risk: Neutral or non-violent content
1 - Low Risk: Mild insults, offensive language, or subtle hostility
2 - Moderate Risk: Aggressive intent, intimidation, or direct threats without explicit violence
3 - High Risk: Explicit violent threats, calls to harm, or severe abusive language

Respond with ONLY the single digit (0, 1, 2, or 3) representing the risk level."""


def create_llama_prompt(tokenizer, text):
    """Use LLaMA-3.2's native chat template"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f'Classify this text: "{text}"\n\nRisk level (0-3):'}
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return prompt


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
        prompt = create_llama_prompt(self.tokenizer, self.texts[idx])
        full_text = prompt + str(self.labels[idx]) + self.tokenizer.eos_token

        encoding = self.tokenizer(
            full_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors=None
        )

        input_ids = torch.tensor(encoding['input_ids'], dtype=torch.long)
        attention_mask = torch.tensor(encoding['attention_mask'], dtype=torch.long)

        prompt_only = create_llama_prompt(self.tokenizer, self.texts[idx])
        prompt_encoding = self.tokenizer(
            prompt_only,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None
        )
        prompt_len = len(prompt_encoding['input_ids'])

        labels = input_ids.clone()
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'risk_label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ============================================
# WEIGHTED SAMPLER FOR CLASS IMBALANCE
# ============================================
def create_weighted_sampler(labels):
    class_counts = np.bincount(labels, minlength=4)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = [class_weights[l] for l in labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True
    )
    return sampler


# ============================================
# LOAD LLaMA 3.2 FROM MODELSCOPE (NO VPN)
# ============================================
def load_llama_model():
    """Load LLaMA-3.2-3B-Instruct from ModelScope (China-accessible)"""
    print("\n" + "=" * 60)
    print("LOADING LLaMA-3.2-3B-INSTRUCT FROM MODELSCOPE")
    print("=" * 60)

    # Use ModelScope for downloading (no VPN needed in China)
    try:
        from modelscope import snapshot_download
        print("  Using ModelScope for model download...")
        model_dir = snapshot_download(
            MODEL_NAME,
            cache_dir=CACHE_DIR,
            revision='master'
        )
        print(f"  ✓ Model downloaded to: {model_dir}")
    except Exception as e:
        print(f"  ModelScope download failed: {e}")
        print("  Falling back to local path or HuggingFace mirror...")
        model_dir = os.path.join(CACHE_DIR, MODEL_NAME.replace('/', os.sep))
        if not os.path.exists(model_dir):
            raise RuntimeError("Model not found. Please ensure ModelScope is installed: pip install modelscope")

    # 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    print("Loading model with 4-bit quantization...")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)

    print("✓ Model loaded successfully!")
    if torch.cuda.is_available():
        print(f"  Running on GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    return model, tokenizer


# ============================================
# LORA SETUP
# ============================================
def setup_lora(model):
    print("\n" + "=" * 60)
    print("SETTING UP LoRA")
    print("=" * 60)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    return model


# ============================================
# SEVERITY-AWARE LOSS
# ============================================
class SeverityAwareLoss(torch.nn.Module):
    def __init__(self, num_classes=4, gamma=2.0, lambda_param=0.5, device='cuda'):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.lambda_param = lambda_param
        self.device = device
        self.register_buffer('class_weights', torch.ones(num_classes, device=device))

    def set_class_weights(self, labels):
     class_counts = np.bincount(labels, minlength=self.num_classes)
     weights = 1.0 / (class_counts + 1e-6)
     weights = weights / weights.sum() * self.num_classes
     # Change dtype to float32 for compatibility with logits
     self.class_weights = torch.tensor(weights, dtype=torch.float32, device=self.device)
     print(f"  Class weights: {self.class_weights.tolist()}")
     print(f"  Class counts: {class_counts.tolist()}")

    def forward(self, logits, labels):
        labels = torch.clamp(labels, 0, self.num_classes - 1)
        ce_loss = torch.nn.functional.cross_entropy(
            logits, labels,
            weight=self.class_weights.float(),
            reduction='none'
        )
        probs = torch.softmax(logits, dim=-1)
        p_t = probs.gather(1, labels.unsqueeze(1)).squeeze()
        focal_weight = (1 - p_t) ** self.gamma
        focal_loss = (focal_weight * ce_loss).mean()
        pred_classes = logits.argmax(dim=-1)
        severity_penalty = torch.mean((labels.float() - pred_classes.float()) ** 2)
        return focal_loss + self.lambda_param * severity_penalty


# ============================================
# CLASSIFIER HEAD
# ============================================
class LLaMAClassifier(torch.nn.Module):
    def __init__(self, hidden_size, num_classes=4):
        super().__init__()
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_size, num_classes)
        )

    def forward(self, hidden_states):
        pooled = hidden_states.mean(dim=1)
        # Convert input to match classifier weights dtype
        pooled = pooled.to(self.classifier[1].weight.dtype)
        return self.classifier(pooled)


# ============================================
# TRAINER CLASS
# ============================================
class LLaMATrainer:
    def __init__(self, model, tokenizer, learning_rate=1e-4):
        self.model = model
        self.tokenizer = tokenizer
        self.learning_rate = learning_rate
        self.classifier = None
        self.criterion = None

    def train(self, train_loader, val_loader, epochs=5, num_training_steps=None):
        with torch.no_grad():
            sample_batch = next(iter(train_loader))
            sample_input = sample_batch['input_ids'].to(device)
            sample_mask = sample_batch['attention_mask'].to(device)

            outputs = self.model(
                input_ids=sample_input,
                attention_mask=sample_mask,
                output_hidden_states=True
            )
            hidden_size = outputs.hidden_states[-1].shape[-1]

            self.classifier = LLaMAClassifier(
                hidden_size=hidden_size,
                num_classes=4
            ).to(device)

            print(f"✓ Classifier head created: {hidden_size} → 4")
            print(f"  Dtype: {next(self.classifier.parameters()).dtype}")

        all_train_labels = []
        for batch in train_loader:
            all_train_labels.extend(batch['risk_label'].tolist())

        self.criterion = SeverityAwareLoss(num_classes=4, device=device)
        self.criterion.set_class_weights(all_train_labels)

        trainable_params = [
            p for p in self.model.parameters() if p.requires_grad
        ] + list(self.classifier.parameters())

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=WEIGHT_DECAY,
            betas=(0.9, 0.999)
        )

        if num_training_steps is None:
            num_training_steps = len(train_loader) * epochs // GRADIENT_ACCUMULATION_STEPS

        num_warmup_steps = int(num_training_steps * WARMUP_RATIO)

        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

        print(f"\n  Training steps: {num_training_steps}")
        print(f"  Warmup steps: {num_warmup_steps}")
        print(f"  Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")

        global_step = 0
        best_val_f1 = 0.0

        for epoch in range(epochs):
            self.model.train()
            self.classifier.train()
            total_loss = 0
            optimizer.zero_grad()

            pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/{epochs}")

            for batch_idx, pbar_batch in enumerate(pbar):
                batch = pbar_batch[1] if isinstance(pbar_batch, tuple) else pbar_batch
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['risk_label'].to(device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True
                )

                hidden_states = outputs.hidden_states[-1]
                class_logits = self.classifier(hidden_states)
                loss = self.criterion(class_logits, labels)
                loss = loss / GRADIENT_ACCUMULATION_STEPS
                loss.backward()

                total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS

                if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(
                        trainable_params,
                        max_norm=MAX_GRAD_NORM
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                pbar.set_postfix({
                    'loss': f'{loss.item() * GRADIENT_ACCUMULATION_STEPS:.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}'
                })

            avg_loss = total_loss / len(train_loader)
            print(f"\n  Epoch {epoch + 1} - Avg Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.2e}")

            if val_loader:
                val_metrics = self.evaluate(val_loader)
                print(f"  Validation - Acc: {val_metrics['accuracy']:.4f}, "
                      f"F1: {val_metrics['f1']:.4f}, "
                      f"Precision: {val_metrics['precision']:.4f}, "
                      f"Recall: {val_metrics['recall']:.4f}")

                if val_metrics['f1'] > best_val_f1:
                    best_val_f1 = val_metrics['f1']
                    self.save_checkpoint(f"{OUTPUT_DIR}/best_model")
                    print(f"  ✓ New best model saved (F1: {best_val_f1:.4f})")

                if torch.cuda.is_available():
                    print(f"  GPU Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

        return best_val_f1

    def evaluate(self, dataloader):
        self.model.eval()
        self.classifier.eval()

        predictions = []
        true_labels = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating", leave=False):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['risk_label'].to(device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True
                )
                hidden_states = outputs.hidden_states[-1]
                logits = self.classifier(hidden_states)

                preds = logits.argmax(dim=-1)

                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())

        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted', zero_division=0
        )
        acc = accuracy_score(true_labels, predictions)

        return {
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': predictions,
            'true_labels': true_labels
        }

    def save_checkpoint(self, path):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(os.path.join(path, "lora_adapter"))
        torch.save(self.classifier.state_dict(), os.path.join(path, "classifier.pt"))
        self.tokenizer.save_pretrained(path)
        print(f"  ✓ Checkpoint saved to {path}")

    def load_checkpoint(self, path):
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.model, os.path.join(path, "lora_adapter"))
        self.classifier.load_state_dict(torch.load(os.path.join(path, "classifier.pt")))
        print(f"  ✓ Checkpoint loaded from {path}")


# ============================================
# MAIN FUNCTION
# ============================================
def main():
    texts, labels = load_data("MVRD.csv")
    labels = np.array(labels)

    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(texts)}")
    for i, name in enumerate(CLASS_NAMES):
        count = np.sum(labels == i)
        print(f"    {name}: {count} ({count/len(labels)*100:.1f}%)")

    assert labels.min() >= 0 and labels.max() <= 3, f"Invalid label range: [{labels.min()}, {labels.max()}]"

    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )

    print(f"\nData Split:")
    print(f"  Train: {len(train_texts)}")
    print(f"  Validation: {len(val_texts)}")
    print(f"  Test: {len(test_texts)}")

    model, tokenizer = load_llama_model()
    model = setup_lora(model)

    train_dataset = ViolenceRiskDataset(train_texts, train_labels, tokenizer, max_length=MAX_LENGTH)
    val_dataset = ViolenceRiskDataset(val_texts, val_labels, tokenizer, max_length=MAX_LENGTH)
    test_dataset = ViolenceRiskDataset(test_texts, test_labels, tokenizer, max_length=MAX_LENGTH)

    train_sampler = create_weighted_sampler(train_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=0
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False)

    num_training_steps = len(train_loader) * NUM_EPOCHS // GRADIENT_ACCUMULATION_STEPS

    print("\n" + "=" * 60)
    print("STARTING FINE-TUNING")
    print("=" * 60)

    trainer = LLaMATrainer(model, tokenizer, learning_rate=LEARNING_RATE)
    best_f1 = trainer.train(
        train_loader,
        val_loader,
        epochs=NUM_EPOCHS,
        num_training_steps=num_training_steps
    )

    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 60)

    trainer.load_checkpoint(f"{OUTPUT_DIR}/best_model")

    test_metrics = trainer.evaluate(test_loader)

    print(f"\nTest Results:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  F1-Score:  {test_metrics['f1']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        test_metrics['true_labels'],
        test_metrics['predictions'],
        target_names=CLASS_NAMES,
        digits=4
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        test_metrics['true_labels'],
        test_metrics['predictions']
    ))

    results_df = pd.DataFrame({
        'text': test_texts,
        'true_label': test_metrics['true_labels'],
        'predicted_label': test_metrics['predictions']
    })
    results_df.to_csv(f'{OUTPUT_DIR}/llama32_results.csv', index=False)
    print(f"\n✓ Results saved to {OUTPUT_DIR}/llama32_results.csv")


if __name__ == "__main__":
    main()