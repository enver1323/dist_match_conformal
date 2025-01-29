import torch
from torch import nn, Tensor


class MutualInformation(nn.Module):

    def __init__(self, sigma=0.01, num_bins=256, normalize=True):
        super(MutualInformation, self).__init__()

        self.sigma = 0.5#sigma
        self.num_bins = 64#num_bins
        self.normalize = normalize
        self.epsilon = 1e-10

        self.bins = nn.Parameter(
            torch.linspace(0, num_bins, num_bins + 1).float(), requires_grad=True
        )

    @property
    def device(self):
        return self.bins.device

    def marginal_pdf(self, values):
        residuals = torch.Tensor(values).to(self.device) - self.bins[None, None, ...]

        kernel_values = torch.exp(-0.5 * (residuals / self.sigma).pow(2)) +self.epsilon

        pdf = torch.mean(kernel_values, dim=-2)
        normalization = torch.sum(pdf, dim=-2,keepdim=True) + self.epsilon
        pdf = pdf / normalization
        #print(pdf[0])
        return pdf, kernel_values

    def jointPdf(self, kernel_values1: Tensor, kernel_values2: Tensor):
        joint_kernel_values = torch.matmul(
            kernel_values1.transpose(-1, -2), kernel_values2
        )

        normalization = (
            torch.sum(joint_kernel_values, dim=(-1, -2), keepdim=True) + self.epsilon
        )
        pdf = joint_kernel_values / normalization

        return pdf

    def min_max_scaler(self, x: Tensor) -> Tensor:
        tgt_shape = list(range(1, x.ndim))
        v_min, v_max = x.amin(tgt_shape, keepdim=True), x.amax(tgt_shape, keepdim=True)
        new_min, new_max = 0, 1
        v = (x - v_min) / (v_max - v_min) * (new_max - new_min) + self.epsilon
        #v[v < new_min] = new_min
        return v

    def getMutualInformation(self, x1: Tensor, x2: Tensor):
        """
        input1: B, C, H, W
        input2: B, C, H, W

        return: scalar
        """

        """
        # Torch tensors for images between (0, 1)
        input1 = input1*255
        input2 = input2*255

        B, C, H, W = input1.shape
        assert((input1.shape == input2.shape))

        x1 = input1.view(B, H*W, C)
        x2 = input2.view(B, H*W, C)
        """

        # print(normalized_mutual_info_score(input1.ravel().detach().cpu().numpy(), input2.ravel().detach().cpu().numpy()))
        x1_ = torch.stack([x1, x2])
        x2_ = torch.stack([x1, x1])

        pdf_x1, kernel_values1 = self.marginal_pdf(self.min_max_scaler(x1_))
        pdf_x2, kernel_values2 = self.marginal_pdf(self.min_max_scaler(x2_))
        #print(x1_[0:3], x2_[0:3], pdf_x1[0:3], pdf_x2[0:3], kernel_values1[0:3], kernel_values2[0:3])
        
        pdf_x1x2 = self.jointPdf(kernel_values1, kernel_values2)

        """
        input1_ = min_max_scaler(input1_)
        pdf, _ = self.marginalPdf(input1_)
        plt.plot(np.linspace(0,96,97), pdf[0].detach().cpu().numpy())
        plt.hist(input1.ravel().detach().cpu().numpy(), np.linspace(0,96,97), density=True)
        plt.savefig('./histogram_test.png')
        """

        H_x1 = - pdf_x1 * torch.log2(pdf_x1 + self.epsilon)
        H_x2 = - pdf_x2 * torch.log2(pdf_x2 + self.epsilon)
        
        H_x1x2 = -torch.sum(pdf_x1x2 * torch.log2(pdf_x1x2 + self.epsilon), dim=(-1))
        #print(H_x1[0], H_x2[0], H_x1x2[0])
        mutual_information = H_x1 + H_x2 - H_x1x2
        # print(mutual_information)
        if self.normalize:
            mutual_information = 2 * mutual_information / (H_x1 + H_x2)
        mutual_information = mutual_information[0] / 2  # .sum().abs()

        return mutual_information.mean(-1)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """
        input1: B, S, C
        input2: B, S, C

        return: scalar
        """

        assert x1.ndim >= 2 and x2.ndim >= 2

        if x1.ndim == 2:
            x1 = x1.unsqueeze(0)
        if x2.ndim == 2:
            x2 = x2.unsqueeze(0)

        return self.getMutualInformation(x1, x2)
