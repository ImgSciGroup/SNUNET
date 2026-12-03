import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, input_channel, output_channel):
        super(BasicBlock, self).__init__()
        self.conv_1 = nn.Conv2d(input_channel, output_channel, kernel_size=(3, 3), padding=(1, 1))
        self.conv_2 = nn.Conv2d(output_channel, output_channel, kernel_size=(3, 3), padding=(1, 1))
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(output_channel)

    def forward(self, x):
        x = self.conv_1(x)
        x = self.relu(x)
        x = self.bn(x)
        x = self.conv_2(x)
        x = self.relu(x)
        x = self.bn(x)
        return x


class BasicBlockRight(nn.Module):
    def __init__(self, input_channel, output_channel):
        super(BasicBlockRight, self).__init__()
        self.conv_1 = nn.Conv2d(input_channel, output_channel, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.conv_2 = nn.Conv2d(output_channel, output_channel, kernel_size=(3, 3), padding=(1, 1))
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(output_channel)

    def forward(self, x):
        # x = F.pad(x, [1, 1, 1, 1], 'zeros')
        x = self.conv_1(x)
        x = self.relu(x)
        x = self.bn(x)
        x = self.conv_2(x)
        x = self.relu(x)
        x = self.bn(x)
        return x


class LeftBlock(nn.Module):
    def __init__(self, input_channel, output_channel):
        super(LeftBlock, self).__init__()
        self.block = BasicBlock(input_channel, output_channel)
        self.pooling = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.block(x)
        x = self.pooling(x)
        return x


class RightBlock(nn.Module):
    def __init__(self, input_channel, output_channel):
        super(RightBlock, self).__init__()
        self.block = BasicBlockRight(input_channel, output_channel)
        self.pooling = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.block(x)
        x = self.pooling(x)
        return x


class CLNet(nn.Module):
    def __init__(self):
        super(CLNet, self).__init__()
        a = 24
        self.LB1 = LeftBlock(6, a)
        self.LB2 = LeftBlock(a, 2 * a)
        self.RB1 = RightBlock(6, a)
        self.RB2 = RightBlock(a, 2 * a)
        self.LB3 = LeftBlock(3 * a, 6 * a)
        self.LB4 = LeftBlock(6 * a, 12 * a)
        self.RB3 = RightBlock(3 * a, 6 * a)
        self.C1 = nn.Conv2d(18 * a, 6 * a, kernel_size=(1, 1))
        self.LB5 = LeftBlock(8 * a, 16 * a)
        self.BB1 = BasicBlock(8 * a, 6 * a)
        self.CT1 = nn.ConvTranspose2d(16 * a, 8 * a, (2, 2), (2, 2))
        self.BB2 = BasicBlock(16 * a, 6 * a)
        self.CT2 = nn.ConvTranspose2d(6 * a, 3 * a, (2, 2), (2, 2))
        self.BB3 = BasicBlock(6 * a, 2 * a)
        self.CT3 = nn.ConvTranspose2d(2 * a, a, (2, 2), (2, 2))
        self.BB4 = BasicBlock(2 * a, a)
        self.CT4 = nn.ConvTranspose2d(a, a, (2, 2), (2, 2))
        self.OC = nn.Conv2d(a, 1, (1, 1), (1, 1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2):
        x = torch.cat([x1, x2],dim=1)
        conv1_1 = self.LB1(x)
        conv2_1 = self.LB2(conv1_1)
        conv2_2 = self.RB1(x)
        conv2_3 = torch.cat([conv2_1, conv2_2], dim=1)
        conv3_1 = self.RB2(conv1_1)
        conv3_2 = self.LB3(conv2_3)


        conv3_3 = torch.cat([conv3_1, conv3_2], dim=1)


        # conv4_1 = self.LB4(conv3_2)
        # print("4_1",conv4_1.shape)
        # conv4_2 = self.RB3(conv2_3)
        # print("4_2", conv4_2.shape)
        # conv4_3 = torch.cat([conv4_1, conv4_2], dim=1)
        # print("4_3", conv4_3.shape)
        # conv4_3 = self.C1(conv4_3)
        # print("4_3",conv4_3.shape)
        #
        # conv4_4 = self.LB5(conv3_3)
        # print("4_4",conv4_4.shape)
        # conv4_4 = torch.cat([conv4_3, conv4_4], dim=1)
        # print("4_4",conv4_4.shape)
        conv_bottom = self.BB1(conv3_3)

        # up423 = self.CT1(conv_bottom)
        # print("up423", up423.shape)
        # up3 = torch.cat([conv3_3, up423], dim=1)
        # print("up3", up3.shape)
        # conv3_4 = self.BB2(up3)
        up322 = self.CT2(conv_bottom)

        up2 = torch.cat([conv2_3, up322], dim=1)
        conv2_4 = self.BB3(up2)
        up221 = self.CT3(conv2_4)
        up1 = torch.cat([conv1_1, up221], dim=1)
        conv1_2 = self.BB4(up1)
        up0 = self.CT4(conv1_2)
        output = self.OC(up0)
        output = self.sigmoid(output)
        return output


# testnet = CLNet()
# x = torch.randn(1, 3, 801,645)
# x1 = torch.randn(1, 3, 801,645)
# y = testnet(x,x1)
# print(y.shape)
