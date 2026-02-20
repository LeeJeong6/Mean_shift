"""
Meanshift Algorithm을 직접 코딩해보자

기본적으로 Kernel은 Gaussian Kernel을 이용

"""

import torch
import matplotlib.pyplot as plt

torch.manual_seed(0)

cluster1 = torch.randn(50, 2) + torch.tensor([3.0, 3.0])
cluster2 = torch.randn(50, 2) + torch.tensor([-3.0, -3.0])

points = torch.cat([cluster1, cluster2], dim=0)

h = 1.0
num_iter = 10

def gaussian_kernel(distance, bandwidth):
    squared = distance ** 2
    divided = squared / (bandwidth**2)
    kernel_value = torch.exp(-divided)
    return kernel_value

def blurring_mean_shift_step(current_points, bandwidth):
    n = current_points.shape[0]
    new_points = []

    for i in range(n):
        yi = current_points[i]

        diff = current_points - yi
        squared_dist = torch.sum(diff ** 2, dim = 1)    
        dist = torch.sqrt(squared_dist)
        weights = gaussian_kernel(dist, bandwidth)
        weights = weights.unsqueeze(1)

        weighted_points = weights * current_points
        numerator = torch.sum(weighted_points, dim=0)

        denominator = torch.sum(weights)

        updated_point = numerator / denominator

        new_points.append(updated_point)

    new_points = torch.stack(new_points, dim=0)

    return new_points

history = [points.clone()]

current = points.clone()

for _ in range(num_iter):
    current = blurring_mean_shift_step(current, h)
    history.append(current.clone())

plt.figure(figsize=(8,8))

for t in [0, 3, 6, 10]:
    pts = history[t]
    plt.scatter(pts[:,0].numpy(), pts[:,1].numpy(), label=f"iter {t}", alpha=0.5)

plt.legend()
plt.title("Blurring Mean Shift")
plt.savefig("meanshift_2.png")
        
