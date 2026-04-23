"""
Minimal PyTorch implementation of a GPT model for teaching LLM architecture.
Clean, documented code focused on understanding the core concepts.
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Set random seed for reproducibility
torch.manual_seed(42)

# Check for CUDA availability
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# ==================== Dataset Preparation ====================

# Download dataset if not present
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')

# Load and prepare data
docs = [line.strip() for line in open('input.txt') if line.strip()]
print(f"num docs: {len(docs)}")

# Create vocabulary: unique characters + special BOS token
uchars = sorted(set(''.join(docs)))
BOS = len(uchars)  # Beginning of Sequence token
vocab_size = len(uchars) + 1
print(f"vocab size: {vocab_size}")

# Character to index and index to character mappings
char_to_idx = {ch: i for i, ch in enumerate(uchars)}
idx_to_char = {i: ch for i, ch in enumerate(uchars)}

# ==================== Dataset Class ====================

class NameDataset(Dataset):
    def __init__(self, docs, block_size):
        self.docs = docs
        self.block_size = block_size
    
    def __len__(self):
        return len(self.docs)
    
    def __getitem__(self, idx):
        doc = self.docs[idx]
        # Convert to indices: [BOS] + characters + [BOS]
        tokens = [BOS] + [char_to_idx[ch] for ch in doc] + [BOS]
        
        # Truncate to block_size + 1 (we need input and target)
        tokens = tokens[:self.block_size + 1]
        
        # Pad if necessary
        if len(tokens) < self.block_size + 1:
            tokens = tokens + [BOS] * (self.block_size + 1 - len(tokens))
        
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        
        return x, y

# ==================== Model Architecture ====================

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        
        # Query, Key, Value projections
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        
        # Causal mask to ensure attention only to previous positions
        self.register_buffer('mask', torch.tril(torch.ones(block_size, block_size)))
    
    def forward(self, x):
        B, T, C = x.shape  # batch, sequence length, embedding dimension
        
        # Calculate Q, K, V
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=2)
        
        # Reshape for multi-head attention: (B, T, n_head, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention to values
        out = attn @ v  # (B, n_head, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        return self.proj(out)


class MLP(nn.Module):
    """Feed-forward network."""
    
    def __init__(self, n_embd):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)
    
    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer block: attention + MLP with residual connections and layer norm."""
    
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd)
    
    def forward(self, x):
        # Pre-norm formulation
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """Minimal GPT model."""
    
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size):
        super().__init__()
        self.block_size = block_size
        
        # Token and position embeddings
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, n_head, block_size) for _ in range(n_layer)
        ])
        
        # Final layer norm and output projection
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx):
        B, T = idx.shape
        
        # Token and position embeddings
        tok_emb = self.wte(idx)  # (B, T, n_embd)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)  # (T, n_embd)
        
        x = tok_emb + pos_emb
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        return logits
    
    def save_model(self, filepath='gpt_model.pt'):
        """Save model weights and configuration to disk."""
        checkpoint = {
            'vocab_size': self.wte.num_embeddings,
            'n_embd': self.wte.embedding_dim,
            'n_head': self.blocks[0].attn.n_head,
            'n_layer': len(self.blocks),
            'block_size': self.block_size,
            'state_dict': self.state_dict(),
        }
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath='gpt_model.pt', device='cpu'):
        """Load model weights and configuration from disk."""
        checkpoint = torch.load(filepath, map_location=device)
        model = cls(
            vocab_size=checkpoint['vocab_size'],
            n_embd=checkpoint['n_embd'],
            n_head=checkpoint['n_head'],
            n_layer=checkpoint['n_layer'],
            block_size=checkpoint['block_size']
        )
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)
        print(f"Model loaded from {filepath}")
        return model
    
    @torch.no_grad()
    def generate(self, max_new_tokens=20, temperature=0.5):
        """Generate new samples from the model."""
        self.eval()
        samples = []
        
        for _ in range(20):  # Generate 20 samples
            # Start with BOS token
            idx = torch.tensor([[BOS]], dtype=torch.long, device=device)
            
            for _ in range(max_new_tokens):
                # Crop context if it exceeds block_size
                idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
                
                # Get predictions
                logits = self(idx_cond)
                logits = logits[:, -1, :] / temperature
                
                # Sample from distribution
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                
                # Stop if we generate BOS (end of sequence)
                if idx_next.item() == BOS:
                    break
                
                # Append to sequence
                idx = torch.cat([idx, idx_next], dim=1)
            
            # Convert to string
            generated_indices = idx[0, 1:].tolist()  # Skip initial BOS
            generated_chars = [idx_to_char.get(i, '') for i in generated_indices]
            samples.append(''.join(generated_chars))
        
        self.train()
        return samples

# ==================== Hyperparameters ====================

batch_size = 64
block_size = 16
n_embd = 64
n_head = 4
n_layer = 2
learning_rate = 3e-4
num_epochs = 10
eval_interval = 100

# ==================== Initialize Model and Optimizer ====================

model = GPT(vocab_size, n_embd, n_head, n_layer, block_size).to(device)
print(f"num params: {sum(p.numel() for p in model.parameters())}")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# ==================== Data Loader ====================

dataset = NameDataset(docs, block_size)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

# ==================== Sampling Before Training ====================

print("\n--- Samples BEFORE training ---")
samples = model.generate()
for i, sample in enumerate(samples, 1):
    print(f"sample {i:2d}: {sample}")

# ==================== Training Loop ====================

print("\n--- Training ---")
model.train()
global_step = 0

for epoch in range(num_epochs):
    for batch_idx, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        
        # Forward pass
        logits = model(x)
        B, T, C = logits.shape
        logits = logits.view(B * T, C)
        y = y.view(B * T)
        
        # Calculate loss
        loss = F.cross_entropy(logits, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Print progress
        if global_step % eval_interval == 0:
            print(f"epoch {epoch+1}/{num_epochs} | step {global_step:4d} | loss {loss.item():.4f}")
        
        global_step += 1

print("\nTraining complete!")

# ==================== Save Model ====================

model.save_model('gpt_model.pt')

# ==================== Sampling After Training ====================

print("\n--- Samples AFTER training ---")
samples = model.generate()
for i, sample in enumerate(samples, 1):
    print(f"sample {i:2d}: {sample}")
