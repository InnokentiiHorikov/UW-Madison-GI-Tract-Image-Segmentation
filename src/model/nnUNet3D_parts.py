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

        self.conv_1 = nn.Conv3d(out_chan*2, out_chan, 
                                kernel_size = 3, padding = 1)
        self.IN1 = nn.InstanceNorm3d(out_chan, affine = True)

        self.conv_2 = nn.Conv3d(out_chan, out_chan, 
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
       
        if self.deep_supervision and self.training:
            ds_out = self.ds_conv(x)
            return x, ds_out

        return x, None


class Out(nn.Module):
    def __init__(self, 
               in_chan, out_chan):
        super(Out, self).__init__() 

        self.conv = nn.Conv3d(in_chan, out_chan, kernel_size = 1)  

    def forward(self, x):
        return self.conv(x)

