import torch
from frechetmean import frechet_mean, Poincare

if __name__ == '__main__':
    # Variable Instantiation
    manifold = Poincare()
    x = torch.rand(2, 3)
    x *= torch.rand(2, 1) / x.norm(dim=-1, keepdim=True)
    x = torch.nn.Parameter(x)
    w = torch.nn.Parameter(torch.ones(2)) #use ones or pass in None for non-weighted mean

    # computation
    y = frechet_mean(x, Poincare(), w)

    # differentiation
    # y.sum().backward()
    # print(x.grad, w.grad)
    for i in range(2):
        print(manifold.dist(y, x[i, :]))