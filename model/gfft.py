import torch
def edge_list_to_adj(edge_index, num_nodes=None, device=None, dtype=None):
    """
    edge_index: LongTensor [2, E]
    return: 邻接矩阵 A (N, N) (float, 对称)
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must be shape (2, E)")
    src, dst = edge_index
    if num_nodes is None:
        num_nodes = int(torch.max(edge_index).item() + 1)

    device = device or edge_index.device
    dtype = dtype or torch.float32
    
    # 创建邻接矩阵
    A = torch.zeros((num_nodes, num_nodes), device=device, dtype=dtype)
    
    # 使用 scatter_add_ 一次性添加所有边（包括对称边）
    # 构造完整的边索引（正向和反向）
    full_src = torch.cat([src, dst])
    full_dst = torch.cat([dst, src])
    
    # 在相应位置填入1，自动处理对称性
    A[full_src, full_dst] = 1.0
    
    return A


def normalized_laplacian(A, eps=1e-12):
    deg = A.sum(dim=1)
    deg_inv_sqrt = torch.pow(torch.clamp(deg, min=eps), -0.5)
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    M = D_inv_sqrt @ A @ D_inv_sqrt
    N = A.size(0)
    L = torch.eye(N, device=A.device, dtype=A.dtype) - M
    return L


def combinatorial_laplacian(A):
    deg = A.sum(dim=1)
    D = torch.diag(deg)
    return D - A


def graph_fourier_basis(A, normed=True):
    """
    计算傅里叶基 U
    return: eigvals [N], eigvecs [N, N]
    """
    L = normalized_laplacian(A) if normed else combinatorial_laplacian(A)
    eigvals, eigvecs = torch.linalg.eigh(L)  # 保证可反传
    return eigvals, eigvecs


def graph_fft(x, edge_index=None, A=None, num_nodes=None, normed=True, weights=None):
    """
    GFT: x_hat = U^T x
    Supports both single signal (1D or 2D) and batch processing (3D)
    For batch processing, x should be of shape (B, N, C) where B is batch size
    """
    device, dtype = x.device, x.dtype
    if A is None:
        if edge_index is None:
            raise ValueError("必须提供 edge_index 或 A")
        A = edge_list_to_adj(edge_index, num_nodes=num_nodes, weights=weights, device=device, dtype=dtype)

    eigvals, eigvecs = graph_fourier_basis(A, normed=normed)
    U = eigvecs
    
    if x.ndim == 1:
        # Single signal, shape (N,)
        x_hat = U.T @ x
    elif x.ndim == 2:
        # Single multi-channel signal or batch of single-channel signals, shape (N, C) or (B, N)
        x_hat = U.T @ x
    elif x.ndim == 3:
        # Batch of multi-channel signals, shape (B, N, C)
        # Process all signals in batch at once: x_hat[b] = U.T @ x[b]
        x_hat = torch.matmul(U.T, x)
    else:
        raise ValueError("x 必须是 (N,), (N, C), (B, N) 或 (B, N, C)")
    return x_hat, eigvals, eigvecs


def graph_ifft(x_hat, eigvecs):
    """
    iGFT: x = U x_hat
    """
    U = eigvecs
    if x_hat.ndim == 1:
        return U @ x_hat
    elif x_hat.ndim == 2:
        return U @ x_hat
    else:
        raise ValueError("x_hat 必须是 (N,) 或 (N, C)")


# ==== 示例 ====
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    edge_index = torch.tensor([[0, 1, 2],
                               [1, 2, 3]], device=device)  # 链式图 0-1-2-3
    N = 4
    x = torch.arange(1, N+1, dtype=torch.float32, device=device)  # 节点信号

    # 变换
    x_hat, eigvals, eigvecs = graph_fft(x, edge_index=edge_index, num_nodes=N)
    print("eigvals:", eigvals)
    print("x_hat:", x_hat)

    # 逆变换
    x_rec = graph_ifft(x_hat, eigvecs)
    print("x_rec:", x_rec)

    # 测试梯度
    x.requires_grad_()
    x_hat, eigvals, eigvecs = graph_fft(x, edge_index=edge_index, num_nodes=N)
    loss = (x_hat**2).sum()
    loss.backward()
    print("x.grad:", x.grad)
