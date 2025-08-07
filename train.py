import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from dataset import AGNewsDataset, load_ag_news
from utils import get_tokenizer, evaluate
from models import EncoderOnlyTransformer
import torch.optim as optim
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_dataset, test_dataset = load_ag_news()
tokenizer = get_tokenizer()
train_dict = AGNewsDataset(tokenizer, train_dataset)
test_dict = AGNewsDataset(tokenizer, test_dataset)

train_dataloader = DataLoader(train_dict, batch_size=32, shuffle=True)
test_dataloader = DataLoader(test_dict, batch_size=32, shuffle=False)

model= EncoderOnlyTransformer(embed_size=128, vocab_size=tokenizer.vocab_size).to(device)
optimizer = optim.Adam(model.parameters(),lr=0.0001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = "min", patience=5, factor=0.5)
loss_fn = nn.CrossEntropyLoss()

num_epochs = 20
all_losses = []
all_accuracies = []
all_losses_test = []
all_accuracies_test = []
for i in range(num_epochs):
    model.train()
    corrects = 0
    total = 0
    losses = 0
    for batch in train_dataloader:
        inputs = batch['input_ids'].to(device)
        labels = batch['label'].to(device)
        outputs = model(inputs, attention_mask=batch['attention_mask'].to(device))
        predictions = torch.argmax(outputs, dim=1)
        loss = loss_fn(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses+=loss.item()
        corrects += (predictions==labels).sum().item()
        total += inputs.size(0)
    avg_loss = losses/len(train_dataloader)
    accuracy = 100 * corrects/total
    all_losses.append(avg_loss)
    all_accuracies.append(accuracy)
    avg_loss_test, accuracy_test = evaluate(test_dataloader, device, model, loss_fn)
    all_losses_test.append(avg_loss_test)
    all_accuracies_test.append(accuracy_test)
    scheduler.step(avg_loss_test)
    print(f"Epoch {i+1}/{num_epochs}: train loss: {avg_loss:.4f}, train accuracy: {accuracy:.2f}%, test loss: {avg_loss_test:.4f}, test accuracy: {accuracy_test:.2f}%")


plt.figure(figsize=(6,12))
plt.subplot(1,2,1)
plt.title("Loss")
plt.plot(all_losses)
plt.plot(all_losses_test)
plt.legend(["Train", "Test"])
plt.subplot(1,2,2)
plt.title("Accuracy")
plt.plot(all_accuracies)
plt.plot(all_accuracies_test)
plt.legend(["Train", "Test"])
plt.tight_layout()
plt.show()

torch.save(model.state_dict(),"model.pth")



