import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import load_dataset
import json
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def load_model_and_tokenizer(model_name):
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right"
    )
    tokenizer.pad_token = tokenizer.eos_token

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # Configure LoRA
    lora_config = LoraConfig(
        r=32,
        lora_alpha=16,
        target_modules=["c_attn", "c_proj", "w1", "w2"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Prepare model for training
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    
    return model, tokenizer

def prepare_dataset(data_path, tokenizer):
    # Load the prompts
    with open(os.path.join(data_path, "prompts.json"), "r", encoding="utf-8") as f:
        prompts = json.load(f)

    # Format the data
    formatted_data = []
    for prompt in prompts:
        text = f"System: {prompt['system']}\nInstruction: {prompt['instruction']}\nOutput: {prompt['output']}"
        formatted_data.append({"text": text})

    # Create dataset
    dataset = load_dataset("json", data_files={"train": formatted_data})
    
    # Tokenize dataset
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=4096,
            return_tensors="pt"
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset["train"].column_names
    )

    return tokenized_dataset

def main():
    # Configuration
    model_name = "Qwen/Qwen-7B"
    data_path = "processed_data"
    output_dir = "spark-tts-out"

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(model_name)

    # Prepare dataset
    dataset = prepare_dataset(data_path, tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=0.0001,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=100,
        eval_steps=100,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        group_by_length=True,
        max_steps=2000
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["train"].select(range(min(100, len(dataset["train"])))),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    )

    # Train
    trainer.train()

    # Save the model
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    main() 