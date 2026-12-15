# Blockchain-Based Multi-Owner Ownership Verification for Federated ML Models

M.Tech thesis research by **Gautam Sahu**, Department of Information Technology, MITS Gwalior.

A system where 5 data owners jointly train a model using Federated Learning (FedAvg), each owner embeds a private trigger-set watermark, and watermark hashes with owner ID and timestamp are stored in an Ethereum smart contract for fair ownership verification and dispute resolution.

## Results (CIFAR-10, ResNet-18, 5 owners, FedAvg 15 rounds)

| Stage | Clean Accuracy | Trigger Detection |
|---|---|---|
| Centralised baseline | 78.92% | — |
| Federated model (best round) | 75.78% | 10.8% (non-watermarked) |
| Watermarked model | 74.88% | **100% for all 5 owners** |

Robustness: fine-tuning 39.6% detection · pruning 100% / 80.4% / 41.0% at 20% / 40% / 60% · compression 100% / 89.6% at 8-bit / 4-bit. Verification threshold: 30% trigger accuracy.

## Files

- `fedavg_training.py` — Federated training with FedAvg (5 owners, 15 rounds, checkpoint saving)
- `watermark_and_attacks.py` — Trigger-set watermark embedding and robustness attacks (fine-tuning, pruning, compression)

## How to Run

```bash
pip install torch torchvision
python fedavg_training.py
python watermark_and_attacks.py
```

A GPU is recommended (tested on Google Colab T4). CIFAR-10 downloads automatically.

## Papers

- 5-page IEEE-format research paper prepared (guide approval in progress)
- 16-page survey paper on ownership verification for federated ML completed

🌐 [Research Website](https://gau71.github.io/ml-owneship-verification/)
