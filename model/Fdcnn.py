import torch
import torch.nn as nn



def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True)
    )

class FDCNN(nn.Module):
    def __init__(self, imgchan=3, img_size=256,filters=[64,128,256],n_class=2):
        super(FDCNN, self).__init__()

        self.dconv_down1 = double_conv(imgchan, filters[0])
        self.dconv_down2 = double_conv(filters[0], filters[1])
        self.dconv_down3 = double_conv(filters[1], filters[2])


        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dconv_up = double_conv(3 + 64+128+256, 64)
        self.conv_last = nn.Conv2d(64, n_class, 1)
        self.sigmoid=nn.Sigmoid()

    def forward(self, m, n):
        # Encode1
        # stage1
        d0 = torch.abs(torch.sub(m, n))
        x1 = self.dconv_down1(m)
        x2 = self.dconv_down1(n)
        d1 = torch.abs(torch.sub(x1, x2))
        x1 = self.pool(x1)
        x2 = self.pool(x2)

        x1 = self.dconv_down2(x1)
        x2 = self.dconv_down2(x2)
        d2 = torch.abs(torch.sub(x1, x2))
        x1 = self.pool(x1)
        x2 = self.pool(x2)

        x1 = self.dconv_down3(x1)
        x2 = self.dconv_down3(x2)
        d3 = torch.abs(torch.sub(x1, x2))

        d3 = self.upsample(self.upsample(d3))
        d2 = self.upsample(d2)

        x = torch.cat([d0, d1,d2,d3], dim=1)

        x= self.dconv_up(x)
        x = self.conv_last(x)

        output = self.sigmoid(x)

        return output
# testnet = FDCNN()
# x = torch.randn(1,3,1104,800)
# x1 = torch.randn(1,3,1104,800)
# y = testnet(x,x1)
# print(y.shape)
