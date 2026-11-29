from cot_arithmetic.tokenizer import Tokenizer
from cot_arithmetic.data import sample_problems, make_example
from cot_arithmetic.model import GPT
import torch

#hyperparameters (paper, Appendix A.3). Model size lives in model.py.
# These never change between runs. What does change (fmt, seed, n_train, n_test) is passed to run().
batch_size = 256
learning_rate = 2.5e-3
epochs = 20
warmup_frac = 0.1  # 10% warmup, then linear decay
log_every = 5  # record the training loss and gradient size every 5 steps
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def build_tensors(pairs, tok, fmt):
    # for each (a, b): make_example gives (prompt tokens, answer tokens) as strings,
    # encode_example turns them into (x, y) lists of ids (y has -100 at prompt positions)
    examples = [tok.encode_example(*make_example(a, b, fmt)) for a, b in pairs]
    xs, ys = zip(*examples)  # list of N (x, y) pairs -> all the xs, all the ys
    return torch.tensor(xs), torch.tensor(ys)  # each (N, T): N problems, T tokens each (T is fixed within a format)


def get_batch(X, Y):
    # randperm shuffles the row numbers 0..N-1; the first batch_size of them are unique random rows
    idx = torch.randperm(X.shape[0])[:batch_size]
    # X[idx] picks those rows: (N, T) -> (B, T), B = batch_size. .to(device) puts them where the model lives
    return X[idx].to(device), Y[idx].to(device)


def get_lr(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps  # ramp up
    # fraction of the decay phase completed: 0 right after warmup, 1 at the last step
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return learning_rate * (1 - progress)  # ramp down


@torch.no_grad()  # no gradients needed when we only measure
def test_loss(model, X, Y):
    model.eval()  # eval mode (turns dropout off)
    _, loss = model(X.to(device), Y.to(device))  # the whole test set in one pass: (n_test, T)
    model.train()  # back to train mode
    return loss.item()


@torch.no_grad()  # no gradients needed when we only measure
def exact_match(model, x, y):
    model.eval()
    seq = x[:, :8].to(device)             # start: the prompts, (N, 8)
    true = y[:, 7:].to(device)            # the correct answers, (N, n_ans)
    n_ans = true.shape[1]

    for i in range(n_ans):
        logits, _ = model(seq)                 # (N, 8+i, A)
        last = logits[:, -1, :]                # (N, A): the last position's scores
        next_id = torch.argmax(last, dim=-1)   # (N,) the predicted
        seq = torch.cat((seq, next_id[:, None]), dim=1)  # append the predicted id to the sequence

    pred = seq[:, 8:]                      # (N, n_ans) the predicted answer ids
    correct = (pred == true).all(dim=1)    # (N,) True
    model.train()  # back to train mode
    return correct.float().mean().item()   # fraction of problems that were exactly correct


def run(seed, n_train, n_test, fmt, epochs=epochs):
    """Train one model on one format and return its results as a dict."""
    torch.manual_seed(seed)  # fixes the starting weights and the batch order
    # D: lists of (a, b) operand pairs. train and test never overlap, and the same seed gives the same D for every format
    train_data, val_data = sample_problems(n_train, n_test, seed=seed)
    tok = Tokenizer(fmt)  # builds the id maps for this format (answer ids 0..A-1, prompt ids after)

    X_train, Y_train = build_tensors(train_data, tok, fmt)  # (n_train, T)
    X_test, Y_test = build_tensors(val_data, tok, fmt)      # (n_test, T)

    # n_in embedding rows (all ids the model reads), A output scores (answer tokens only)
    model = GPT(tok.n_in, tok.A).to(device)

    # Learning rate schedule: linear warmup from 0 up to learning_rate over the first 10% of steps,
    # then linear decay back down to 0 at the last step
    steps_per_epoch = n_train // batch_size  # batches needed to see (about) every training problem once
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(warmup_frac * total_steps)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # evaluate once per epoch, but at most about 50 times per run (tiny datasets have thousands of epochs)
    eval_every = max(steps_per_epoch, total_steps // 50)
    history = []  # every log_every steps: step, learning rate, train loss, gradient norm
    evals = []    # once per epoch: step, test loss, test exact-match

    for step in range(total_steps):
        # set this step's learning rate on the optimizer
        lr = get_lr(step, warmup_steps, total_steps)
        for group in optimizer.param_groups:
            group['lr'] = lr

        xb, yb = get_batch(X_train, Y_train)  # (B, T) inputs and targets
        _, loss = model(xb, yb)               # loss only counts answer positions (targets of -100 are skipped)
        optimizer.zero_grad(set_to_none=True) # clear the previous step's gradients
        loss.backward()                       # compute gradients
        if step % log_every == 0:
            # total size of all gradients (a max_norm of infinity means: measure it, never clip it)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf')).item()
            history.append({"step": step, "lr": lr, "train_loss": loss.item(), "grad_norm": grad_norm})
        optimizer.step()                      # update the weights

        if step % eval_every == 0 or step == total_steps - 1:  # roughly once per epoch: print and record
            t_loss = test_loss(model, X_test, Y_test)
            acc = exact_match(model, X_test, Y_test)
            evals.append({"step": step, "test_loss": t_loss, "exact_match": acc})
            print(f"step {step}/{total_steps}  epoch {step // max(1, steps_per_epoch)}  lr {lr:.5f}  "
                  f"train loss {loss.item():.4f}  test loss {t_loss:.4f}  exact-match {acc:.4f}")

    return {
        "fmt": fmt, "seed": seed, "n_train": n_train, "n_test": n_test, "steps": total_steps,
        "train_loss": loss.item(),
        "test_loss": test_loss(model, X_test, Y_test),
        "exact_match": exact_match(model, X_test, Y_test),
        "history": history,
        "evals": evals,
    }


if __name__ == "__main__":
    result = run(seed=0, n_train=10_000, n_test=2_000, fmt="k1")  # change fmt here to try another format
    print(f"exact-match accuracy on the test set ({result['fmt']}): {result['exact_match']:.4f}")
