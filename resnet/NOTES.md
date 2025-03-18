# Notes while implementing

- First try: skipped the stride-2 downsampling and got `out.shape != x.shape` in the residual. The shortcut needs a 1x1 conv whenever the shape changes.
- SGD + momentum 0.9 + cosine LR schedule is the canonical CIFAR recipe. Adam was ~2pp worse test accuracy at the same budget.
- Augmentation (random crop + flip) matters a lot — skipping it dropped ~4pp.
- Final test accuracy on CIFAR-10 after 50 epochs: ~92% on my reimpl. Paper-level for ResNet-18 on CIFAR is ~93%, so close enough.
