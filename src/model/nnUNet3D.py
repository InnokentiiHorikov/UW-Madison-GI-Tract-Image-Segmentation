from UNet3d_parts import *

from torch import nn
from torch.nn.functional import pad


class Encode(nn.Module):
    def __init__(self, 
               in_chan, out_chan,
               kernel, stride):
        super(Encode, self).__init__()


        padding = kernel // 2 if isinstance(kernel, int) else tuple(k // 2 for k in kernel)
        
        self.conv_1 = nn.Conv3d(in_chan, out_chan, 
                                kernel_size = kernel, stride = stride, padding = padding)
        self.IN1 = nn.InstanceNorm3d(out_chan, affine = True)

                    
        self.conv_2 = nn.Conv3d(out_chan, out_chan, kernel_size = kernel, padding = padding)
        self.IN2 = nn.InstanceNorm3d(out_chan, affine = True)
        
        self.leaky_relu = nn.LeakyReLU(0.01, inplace = True)
   
    def forward(self, _input):

            x = self.conv_1(_input)
            x = self.IN1(x)
            x = self.leaky_relu(x)
            
            x = self.conv_2(x)
            x = self.IN2(x)
            output = self.leaky_relu(x)

            return output


class Decode(nn.Module):
    def __init__(self, 
               in_chan, out_chan, num_classes, stride,      
                 deep_supervision):
        super(Decode, self).__init__() 

        self.deep_supervision =  deep_supervision
                   
        self.convTP = nn.ConvTranspose3d(in_chan, out_chan, 
                                         kernel_size=stride, stride = stride)

        self.conv_1 = nn.Conv3d(out_chan*2, out_chan, stride = 1,
                                kernel_size = 3, padding = 1)
        self.IN1 = nn.InstanceNorm3d(out_chan, affine = True)

        self.conv_2 = nn.Conv3d(out_chan, out_chan, stride = 1, 
                                kernel_size = 3, padding = 1)
                   
        self.IN2 = nn.InstanceNorm3d(out_chan, affine = True)
        
        self.leaky_relu = nn.LeakyReLU(0.01, inplace = True)    
        
        if self.deep_supervision:
            self.ds_conv = nn.Conv3d(out_chan, num_classes, kernel_size=1)

        

    def forward(self, input1, input2):

        x = self.convTP(input1)
        
        diffZ = input2.size()[2] - x.size()[2]
        diffY = input2.size()[3] - x.size()[3]
        diffX = input2.size()[4] - x.size()[4]

        x = pad(x, [diffX // 2, diffX - diffX // 2,
                      diffY // 2, diffY - diffY // 2,
                      diffZ // 2, diffZ - diffZ // 2])
        x = torch.cat([input2, x], dim = 1)
        
        x = self.leaky_relu(self.IN1(self.conv_1(x)))
        x = self.leaky_relu(self.IN2(self.conv_2(x)))
        
        

        if self.deep_supervision:
            ds_out = self.ds_conv(x)
            return x, ds_out 
            
        return x, None
            

        



class UNet(nn.Module):
    def __init__(self, configs):
        super(UNet, self).__init__()
        
        self.n_channels = configs['in_channels']
        self.n_classes = configs['num_classes']
        self.kernel = configs['kernel']
        self.encode_stride = configs['stride']
        self.encode_channels = configs['channels']
        
        self.deep_supervision = configs['deep_supervision']
        self.decode_channels = self.encode_channels[:-1][::-1]
        self.decode_stride = self.encode_stride[1:][::-1]

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        in_ch = self.n_channels

        #Encoding Part
        for out_ch, k, s in zip(self.encode_channels, self.kernel, self.encode_stride):
            self.encoders.append(
                Encode(in_chan=in_ch, out_chan=out_ch, kernel=k, stride=s)
                )
            in_ch = out_ch

        #Decoding Part
        for out_ch, s, d_s in zip(self.decode_channels, self.decode_stride, self.deep_supervision):
            self.decoders.append(
                Decode(in_chan=in_ch, out_chan=out_ch, stride=s,
                       num_classes = self.n_classes, deep_supervision = d_s)
            )
            in_ch = out_ch


    def forward(self, x):
        skips = []

        for encode_layer in self.encoders:
            x = encode_layer(x)
            skips.append(x)
        
        skips = skips[:-1][::-1]
        
        outputs = []
        
        for skip, decode_layer in zip(skips, self.decoders):
            x, ds_out = decode_layer(x, skip)
            if ds_out is not None:
                if not self.training:
                    outputs = []
                outputs.append(ds_out)


        if self.training:
            outputs = outputs[::-1]
            return outputs
            
        return outputs[0]

    
    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint(self.inc)
        
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        
        self.outc = torch.utils.checkpoint(self.outc)





def init_weights(m: nn.Module,
                 weights: dict[str, float]):
    
    if isinstance(m, nn.Conv3d):
        nn.init.kaiming_normal_(m.weight, a=0.01,
                                mode='fan_out', nonlinearity='leaky_relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, weights['conv3d_bias'])
    
        
    elif isinstance(m, nn.InstanceNorm3d):
        if m.weight is not None:
            nn.init.constant_(m.weight, 1.0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)

