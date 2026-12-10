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


class Up(nn.Module):
    def __init__(self, 
               in_chan, out_chan):
        super(Up, self).__init__() 

        self.up = nn.ConvTranspose3d(in_chan, in_chan // 2, kernel_size=2)
        self.conv = Right(in_chan, out_chan)    
        

    def forward(self, input1, input2):
            
        x1 = self.up(input1)
        
        diffZ = input2.size()[2] - x1.size()[2]
        diffY = input2.size()[3] - x1.size()[3]
        diffX = input2.size()[4] - x1.size()[4]

        x1 = pad(x1, [diffX // 2, diffX - diffX // 2,
                      diffY // 2, diffY - diffY // 2,
                      diffZ // 2, diffZ - diffZ // 2])
        
        x = torch.cat([input2, x1], dim=1)
        return self.conv(x)




class Out(nn.Module):
    def __init__(self, 
               in_chan, out_chan):
        super(Out, self).__init__() 

        self.conv = nn.Conv3d(in_chan, out_chan, kernel_size = 1)  

    def forward(self, x):
        return self.conv(x)

