import torch.nn as nn
import torch


#depths -> 32, 64, 256, 512
class custom_unet(nn.Module): #assuming 3X512x512 input size
    def __init__(self, depths):
        super().__init__()
        self.depth_list = depths
        
        self.eblock_1 = nn.Sequential(
            nn.Conv2d(in_channels = 3, out_channels = self.depth_list[0], kernel_size = 3, padding = 1), # (32, 512, 512) 
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[0], out_channels = self.depth_list[0], kernel_size = 3, padding = 1), # (32, 512, 512)
            nn.ReLU()
        )

        self.eblock_2 = nn.Sequential(
            nn.MaxPool2d(kernel_size = 2, stride = 2), #downsample (32, 256, 256)
            nn.Conv2d(in_channels = self.depth_list[0], out_channels = self.depth_list[1], kernel_size = 3, padding = 1), # (64, 256, 256) 
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[1], out_channels = self.depth_list[1], kernel_size = 3, padding = 1), # (64, 256, 256)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[1], out_channels = self.depth_list[1], kernel_size = 3, padding = 1), # (64, 256, 256)
            nn.ReLU()
        )

        self.eblock_3 = nn.Sequential(
            nn.MaxPool2d(kernel_size = 2, stride = 2), #downsample (64, 128, 128)
            nn.Conv2d(in_channels = self.depth_list[1], out_channels = self.depth_list[2], kernel_size = 3, padding = 1), # (256, 128, 128) 
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[2], out_channels = self.depth_list[2], kernel_size = 3, padding = 1), # (256, 128, 128)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[2], out_channels = self.depth_list[2], kernel_size = 3, padding = 1), # (256, 128, 128)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[2], out_channels = self.depth_list[2], kernel_size = 3, padding = 1), # (256, 128, 128)
            nn.ReLU() 
        )

        self.bottle_neck = nn.Sequential(
            nn.MaxPool2d(kernel_size = 2, stride = 2), #downsample (256, 64, 64)
            nn.Conv2d(in_channels = self.depth_list[2], out_channels = self.depth_list[3], kernel_size = 3, padding = 1), # (512, 64, 64) 
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[3], out_channels = self.depth_list[3], kernel_size = 3, padding = 1), # (512, 64, 64)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[3], out_channels = self.depth_list[3], kernel_size = 3, padding = 1), # (512, 64, 64)
            nn.ReLU(), #now upsample
            nn.ConvTranspose2d(in_channels = self.depth_list[3], out_channels = self.depth_list[2], kernel_size = 2, stride = 2), # (256, 128, 128) 
            nn.ReLU()
        ) #concatenate output with eblock_3 output

        self.dblock_3 = nn.Sequential( #input will be (512, 128, 128)
            nn.Conv2d(in_channels = self.depth_list[3], out_channels = self.depth_list[2], kernel_size = 3, padding = 1), # (256, 128, 128)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[2], out_channels = self.depth_list[2], kernel_size = 3, padding = 1), # (256, 128, 128)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[2], out_channels = self.depth_list[2], kernel_size = 3, padding = 1), # (256, 128, 128)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[2], out_channels = self.depth_list[2], kernel_size = 3, padding = 1), # (256, 128, 128)
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels = self.depth_list[2], out_channels = self.depth_list[1], kernel_size = 2, stride = 2), # (64, 256, 256) 
            nn.ReLU()
        )#concatenate output with eblock_2 output

        self.dblock_2 = nn.Sequential( #input will be (128, 256, 256)
            nn.Conv2d(in_channels = 2*self.depth_list[1], out_channels = self.depth_list[1], kernel_size = 3, padding = 1), # (64, 256, 256)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[1], out_channels = self.depth_list[1], kernel_size = 3, padding = 1), # (64, 256, 256)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[1], out_channels = self.depth_list[1], kernel_size = 3, padding = 1), # (64, 256, 256)
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels = self.depth_list[1], out_channels = self.depth_list[0], kernel_size = 2, stride = 2), # (32, 512, 512) 
            nn.ReLU() 
        )#concatenate output with eblock_1 output

        self.dblock_1 = nn.Sequential( #input will be (64, 512, 512)
            nn.Conv2d(in_channels = self.depth_list[1], out_channels = self.depth_list[0], kernel_size = 3, padding = 1), # (32, 512, 512)
            nn.ReLU(),
            nn.Conv2d(in_channels = self.depth_list[0], out_channels = self.depth_list[0], kernel_size = 3, padding = 1), # (32, 512, 512)
            nn.ReLU(),
        )

        self.final_block = nn.Conv2d(in_channels = self.depth_list[0], out_channels = 3, kernel_size = 3, padding = 1) # (3, 512, 512)
        self.normalizing_sig = nn.Sigmoid()

    def forward(self, x):
        e1 = self.eblock_1(x)
        e2 = self.eblock_2(e1)
        e3 = self.eblock_3(e2)

        b = self.bottle_neck(e3)

        d3 = self.dblock_3(torch.cat((b, e3), dim=1))
        d2 = self.dblock_2(torch.cat((d3, e2), dim=1))
        d1 = self.dblock_1(torch.cat((d2, e1), dim=1))

        return self.normalizing_sig(self.final_block(d1))


            