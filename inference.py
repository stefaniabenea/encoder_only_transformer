from utils import get_tokenizer
import torch
import argparse
from models import EncoderOnlyTransformer
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ["World", "Sports", "Business", "Sci/Tech"]
tokenizer = get_tokenizer()
parser = argparse.ArgumentParser()
parser.add_argument("--text", type=str, required=True, help="Text to classify")
args = parser.parse_args()
encoded = tokenizer(args.text, padding = 'max_length', truncation =True,max_length=128, return_tensors='pt', add_special_tokens=True)
inputs = encoded['input_ids'].to(device)
attention_mask = encoded['attention_mask'].to(device)

model= EncoderOnlyTransformer(embed_size=256, vocab_size=tokenizer.vocab_size).to(device)
a = torch.load('model.pth')
model.load_state_dict(a)
model.eval()
model.to(device)

with torch.no_grad():
    output = model(inputs, attention_mask=attention_mask)
    probabilities = F.softmax(output, dim=1)
    prediction = torch.argmax(probabilities, dim=1).item()
    print(f"Predicted class: {class_names[prediction]}")
    





