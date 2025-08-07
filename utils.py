from transformers import AutoTokenizer
import torch


def get_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    return tokenizer

def tokenize_batch(tokenizer, texts):
    encoded = tokenizer(texts, padding = 'max_length', truncation =True,max_length=128, return_tensors='pt', add_special_tokens=True)
    return encoded['input_ids'], encoded['attention_mask']

def evaluate(test_dataloader, device, model, loss_fn):
    model.eval()
    corrects = 0
    total = 0
    losses = 0
    with torch.no_grad():
        for batch in test_dataloader:
            inputs = batch['input_ids'].to(device)
            labels = batch['label'].to(device)
            outputs = model(inputs, attention_mask=batch['attention_mask'].to(device))
            predictions = torch.argmax(outputs, dim=1)
            loss = loss_fn(outputs, labels)
            losses+=loss.item()
            corrects += (predictions==labels).sum().item()
            total += inputs.size(0)
    avg_loss = losses/len(test_dataloader)
    accuracy = 100 * corrects/total
    model.train()
    return avg_loss, accuracy