# ResNet

Paper: "Deep Residual Learning for Image Recognition" — He, Zhang, Ren, Sun (2016).

## The core idea
Stacking more layers shouldn't hurt, but plain networks get *worse* past ~20 layers. Residual connections (`y = F(x) + x`) let gradients bypass layers, making very deep nets trainable.

## What I built
A minimal ResNet-18 for CIFAR-10. The original paper uses ImageNet-sized stems; I use the CIFAR variant (3x3 first conv, no initial pool).

## What surprised me
- Without BN, residual blocks didn't train well at depth. Removing BN and keeping skips still didn't help. The combination is what makes ResNet work.
- Initializing the second BN in each block with γ=0 (the "zero init" trick from later papers) trains more stably.
