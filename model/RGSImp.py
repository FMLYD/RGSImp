from .ot_imp import *
from .gfft import *
# 定义默认设备
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import torch
from sklearn.base import TransformerMixin
class RGSImp(TransformerMixin):
    """Sinkhorn imputation can be used to impute quantitative data and it relies on the idea that two batches extracted randomly from the same dataset should share the same distribution and consists in minimizing optimal transport distances between batches.

    Args:
        eps: float, default=0.01
            Sinkhorn regularization parameter.
        lr : float, default = 0.01
            Learning rate.
        opt: torch.nn.optim.Optimizer, default=torch.optim.Adam
            Optimizer class to use for fitting.
        n_epochs : int, default=15
            Number of gradient updates for each model within a cycle.
        batch_size : int, defatul=256
            Size of the batches on which the sinkhorn divergence is evaluated.
        n_pairs : int, default=10
            Number of batch pairs used per gradient update.
        noise : float, default = 0.1
            Noise used for the missing values initialization.
        scaling: float, default=0.9
            Scaling parameter in Sinkhorn iterations
    """

    def __init__(
            self,
            lr: float = 1e-2,
            opt: Any = torch.optim.Adam,
            n_epochs: int = 500,
            batch_size: int = 512,
            n_pairs: int = 1,
            noise: float = 1e-2,
            reg_sk: float = 1,
            numItermax: int = 1000,
            stopThr=1e-9,
            normalize=0,
            m=1,
            k=1
    ):
        self.lr = lr
        self.opt = opt
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.n_pairs = n_pairs
        self.noise = noise
        self.reg_sk = reg_sk
        self.numItermax = numItermax
        self.stopThr = stopThr
        self.normalize = normalize
        self.sk = SamplesLoss("sinkhorn", p=2, blur=reg_sk, scaling=.9, backend="tensorized")
        self.m=m
        self.khopimputer=KHopImputation(k=1)


    def fit_transform(self, X: pd.DataFrame, edge_index, *args: Any, **kwargs: Any) -> pd.DataFrame:
        X = torch.tensor(X).to(DEVICE)
        edge_index=torch.tensor(edge_index).to(DEVICE)
        num_nodes=X.shape[1]
        A = edge_list_to_adj(edge_index, num_nodes=num_nodes, device=DEVICE, dtype=X.dtype)
        
        X = X.clone()
        n, d = X.shape
        
        if self.batch_size > n // 2:
            e = int(np.log2(n // 2))
            self.batch_size = 2 ** e
        
        mask = torch.isnan(X).double().cpu()
        imps = (self.noise * torch.randn(mask.shape, device=DEVICE).double() )[mask.bool()]

        #imps = (self.noise * torch.randn(mask.shape, device=DEVICE).double() + self.khopimputer.fit_transform(X,A))[mask.bool()]
        imps = imps.to(DEVICE)
        mask = mask.to(DEVICE)
        imps.requires_grad = True


        optimizer = self.opt([imps], lr=self.lr)
        
        # 添加早停机制

        for i in range(self.n_epochs):
            X_filled = X.detach().clone()
            X_filled[mask.bool()] = imps
            loss: SamplesLoss = 0
            def gfft(X_filled):
                X_filled = X_filled.unsqueeze(-1) if X_filled.ndim == 2 else X_filled
                
                # Process all samples in batch instead of looping through each one
                # X_filled is of shape (B, N, 1) where B is batch size, N is num_nodes
                f, _, eigvec = graph_fft(X_filled, A=A, num_nodes=X_filled.shape[1])
                
                # Squeeze the last dimension that we added
                f = f.squeeze(-1) if f.ndim == 3 and f.shape[-1] == 1 else f
                # For eigenvectors, we need to replicate them for each sample in the batch
                # Since they're the same for all samples (same graph)
                eigvecs = eigvec.unsqueeze(0).repeat(X_filled.shape[0], 1, 1)
                
                X_filled = f
                return X_filled
            for _ in range(self.n_pairs):
                idx1 = np.random.choice(n, self.batch_size, replace=False)
                idx2 = np.random.choice(n, self.batch_size, replace=False)

                X1 = X_filled[idx1]
                X2 = X_filled[idx2]
                X1=gfft(X1)
                X2=gfft(X2)
             
                # x_miss = np.expand_dims(x_miss, axis=-1)

                M = (X1[:, None, :] - X2[None, :, :]).abs().sum(-1)

                if self.normalize == 1:
                    M = M / M.max()
                a, b = torch.ones((self.batch_size,), device=M.device) / self.batch_size, torch.ones((self.batch_size,),
                                                                                                     device=M.device) / self.batch_size
                pi = ot.partial.partial_wasserstein(a.cpu(), b.cpu(), M.cpu(), m=self.m).to(DEVICE)
                # pi=ot.sinkhorn2(a, b, M, self.reg_sk, numItermax=self.numItermax, stopThr=self.stopThr)
                loss = loss + (pi * M).sum() / self.m
                # loss = loss + ot.sinkhorn2(a, b, M, self.reg_sk, numItermax=self.numItermax, stopThr=self.stopThr)
                # loss = loss + self.sk(X1, X2)
            print(f'epochs: {i}   loss{loss.item()}')
            
   
                
            if torch.isnan(loss).any() or torch.isinf(loss).any():
                # Catch numerical errors/overflows (should not happen)
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        X_filled = X.detach().clone()
        X_filled[mask.bool()] = imps

        return X_filled.detach().cpu().numpy()

