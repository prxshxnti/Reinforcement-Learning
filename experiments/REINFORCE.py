"""
This is a minimal RL training Loop using REINFORCE

In supervised learning, the loss comes from comparing predictions against target labels.
In RL, the policy generates its own actions, receives reward feedback, and uses that feedback to construct a learning signal.

REINFORCE:
1. You give the policy model a prompt.
2. The model generates its own response.
3. Your reward mechanism evaluates that response.
4. REINFORCE updates the policy to increase the probability of responses that receive higher rewards.


Implementation:
1. Dataset and DataLoader — prompts, tokenization, batching.
2. Epoch and batch iteration — feed batches to the policy.
3. Response sampling — generate responses stochastically from the current policy.
4. Reward calculation — evaluate generated responses.
5. Log-probability calculation — obtain probabilities of sampled tokens.
6. REINFORCE loss and optimization — construct the loss and update the policy.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
import torch

# 1. Initialize Policy model, optimizer, prompt dataset and Reward mechanism
model_name = "Qwen/Qwen2-0.5B"
policy_model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

optimizer = torch.optim.AdamW(policy_model.parameters(), lr = 1e-5)

data = load_dataset("databricks/databricks-dolly-15k")["train"]
batch_size = 32 * 5
prompts = [d["instruction"] for d in data ][:batch_size]
max_seq_len = 512

class ReinforceDataset(Dataset): 
    def __init__(self, ds, tokenizer, max_seq_len):
        super().__init__()
        self.ds = ds
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __getitem__(self, index):
        item = self.ds[index]
        return tokenizer.encode(item, padding="max_length", max_length=self.max_seq_len, truncation=True)

    def __len__(self):
        return len(self.ds)
    
train_dataset = ReinforceDataset(prompts, tokenizer, max_seq_len)
train_loader = DataLoader(train_dataset, batch_size=32)

def basic_reward_mechanism(response_tokens): 
    rewards = []
    for tokens in response_tokens: 
        response = tokenizer.decode(tokens, skip_special_tokens=True).strip()

        # Non-empty, properly formatted sentence
        if len(response) != 0 and response[0].isupper() and response[-1] in [ ".", "!", "?"]: 
            rewards.append(1.0) 
        else: # Empty or malformed response
            rewards.append(0.0) 

    return torch.tensor(rewards, dtype=torch.float32)

# Training Loop 

num_epochs = 10 

for epoch in range(num_epochs): 

    # 2. Generate Responses 

    for batch in train_loader: 

        # batch : (B, S)
        sampled_tokens = policy_model.generate(batch, do_sample=True, temperature=0.8, max_new_tokens=50) # These responses are sampled actions/trajectories from the current policy.

        prompt_tokens = sampled_tokens[:, :batch.shape[1]]
        response_tokens = sampled_tokens[:, batch.shape[1]:]

        # 3. Calculate rewards - Evaluate the generated responses using a reward function or reward model.
        rewards = basic_reward_mechanism(response_tokens) #(B, S) -> (B, )

    
        # 4. Calculate policy loss 
        # We want to increase the probability of responses that received higher rewards using a basic REINFORCE loss 

        # Calculating log probabilities of sampled response tokens 
        input_tokens = torch.cat([prompt_tokens, response_tokens], dim=1)
        outputs = policy_model(input_tokens)
        logits = outputs.logits
        log_probs = torch.log_softmax(logits, dim=-1)

        # Now each position contains the log probability distribution over the vocabulary. 
        # we don't want the probability of every possible token. We want the probability distribution of the token that our model actually sampled.
        sampled_tokens_probs = log_probs[:, :-1, :].gather(
            dim=-1, 
            index=input_tokens[:, 1:].unsqueeze(-1)
        ).squeeze(-1)

        sampled_resp_tokens_probs = sampled_tokens_probs[:, batch.shape[1]-1:]
        sequence_probs = sampled_resp_tokens_probs.sum(dim=-1) #(B, )

        loss = - (rewards * sequence_probs).mean() # -( 1 / batch_size ) * torch.sum(rewards * sampled_resp_tokens_probs ) # L = -1/B( averaged on all prompts ( r_i * sum of token log(probs of y_i | x_i) of that response))

        # 5. Update the policy 

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # The difference is that the loss was constructed from sampled responses and their reward feedback, rather than target labels.

