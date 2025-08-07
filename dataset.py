import torch
from datasets import load_dataset
from torch.utils.data import Dataset

def load_ag_news():
    train_dataset = load_dataset('ag_news', split='train')
    test_dataset = load_dataset('ag_news', split='test')
    return train_dataset, test_dataset

class AGNewsDataset(Dataset):
    def __init__(self, tokenizer, dataset):
        super().__init__()
        self.tokenizer = tokenizer
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        item = self.dataset[index]
        text = item['text']
        label = item['label']

        encoded = self.tokenizer(text,
                                 padding='max_length',
                                 truncation=True,
                                 max_length=128,
                                 return_tensors='pt')
        
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'label': torch.tensor(label, dtype=torch.long)
        }




if __name__ == "__main__":
    train_dataset, test_dataset = load_ag_news()
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")


