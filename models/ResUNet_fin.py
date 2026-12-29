"""Denoiser of the proposed network: half-split ResUNet with learned feature splitting
and proximal-parameter (sigma) conditioning. Extracted unchanged from the original ResUNet_fin.py;
parameter names are identical, so the released checkpoint loads with strict=True.
Building blocks follow the ResUNet of Zhang et al., "Deep unfolding network for image
super-resolution", CVPR 2020 (see resnet_basicblock.py)."""
import torch
import torch.nn as nn
import numpy as np
import resnet_basicblock as B

class SplitConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.low_branch  = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.high_branch = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)

    def forward(self, x):
        base = self.low_branch(x)
        resid = self.high_branch(x) - base
        return resid, base


class ResUNet_halfsplit_conv_novel_sigma(nn.Module):
	def __init__(self, in_nc=2, out_nc=1, nc=[32, 64, 128, 256], nb=2, act_mode='R', downsample_mode='strideconv', upsample_mode='convtranspose'):
		super(ResUNet_halfsplit_conv_novel_sigma, self).__init__()
		#self.mid = nc
		self.split1=SplitConvBlock(nc[0],nc[0])
		self.split2=SplitConvBlock(nc[1],nc[1])
		self.split3=SplitConvBlock(nc[2],nc[2])
		self.split4=SplitConvBlock(nc[3],nc[3])
		#self.fgsa1 = FGSA(nc[0])
		#self.fgsa2 = FGSA(nc[1])
		#self.fgsa3 = FGSA(nc[2])
		#self.fgsa4 = FGSA(nc[3])
        
        
		self.m_head = B.conv(in_nc, nc[0], bias=False, mode='C')
		# downsample
		downsample_block = B.downsample_strideconv	
		self.m_down1 = B.sequential(*[B.ResBlock(nc[0], nc[0], bias=False, mode='C'+act_mode+'C') for _ in range(nb)], downsample_block(nc[0], nc[1], bias=False, mode='2'))
		self.m_down2 = B.sequential(*[B.ResBlock(nc[1], nc[1], bias=False, mode='C'+act_mode+'C') for _ in range(nb)], downsample_block(nc[1], nc[2], bias=False, mode='2'))
		self.m_down3 = B.sequential(*[B.ResBlock(nc[2], nc[2], bias=False, mode='C'+act_mode+'C') for _ in range(nb)], downsample_block(nc[2], nc[3], bias=False, mode='2'))
		self.m_body  = B.sequential(*[B.ResBlock(nc[3], nc[3], bias=False, mode='C'+act_mode+'C') for _ in range(nb)])

		# upsample 
		upsample_block = B.upsample_convtranspose
		self.m_up3 = B.sequential(upsample_block(nc[3], nc[2], bias=False, mode='2'), *[B.ResBlock(nc[2], nc[2], bias=False, mode='C'+act_mode+'C') for _ in range(nb)])
		self.m_up2 = B.sequential(upsample_block(nc[2], nc[1], bias=False, mode='2'), *[B.ResBlock(nc[1], nc[1], bias=False, mode='C'+act_mode+'C') for _ in range(nb)])
		self.m_up1 = B.sequential(upsample_block(nc[1], nc[0], bias=False, mode='2'), *[B.ResBlock(nc[0], nc[0], bias=False, mode='C'+act_mode+'C') for _ in range(nb)])
		self.m_tail = B.conv(nc[0], out_nc, bias=False, mode='C')

	def forward(self, x):
	
		h, w = x.size()[-2:]
		paddingBottom = int(np.ceil(h/8)*8-h)
		paddingRight = int(np.ceil(w/8)*8-w)
		x = nn.ReplicationPad2d((0, paddingRight, 0, paddingBottom))(x)

		x1 = self.m_head(x)
		x1l,x1h=self.split1(x1)
		#x1h = self.fgsa1(x1h)
		x2 = self.m_down1(x1l)
		x2l,x2h=self.split2(x2)
		#x2h = self.fgsa2(x2h)
		x3 = self.m_down2(x2l)
		x3l,x3h=self.split3(x3)
		#x3h = self.fgsa3(x3h)
		x4 = self.m_down3(x3l)
		x4l,x4h=self.split4(x4)
		#x4h = self.fgsa4(x4h)
		x = self.m_body(x4l)
		x = self.m_up3(x+x4h)
		x = self.m_up2(x+x3h)
		x = self.m_up1(x+x2h)
		x = self.m_tail(x+x1h)
		x = x[..., :h, :w]
		return x
