import numpy as np
import torch
import cv2 as cv
from utils.utils_torch import img_to_tens, scalar_to_tens


def p4ip_wrapper_pad(y, k, M, p4ip):
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	H, W = np.shape(y)[0], np.shape(y)[1]
	H1, W1 =  np.int32(H/2), np.int32(W/2)  
	y_pad = np.pad(y, ((H1,H1),(W1,W1)), mode='symmetric')

	Ht = img_to_tens(k).to(device).float()	
	yt = img_to_tens(y_pad).to(device)
	Mt = scalar_to_tens(M).to(device)
	with torch.no_grad():
		x_rec_list = p4ip(yt,Ht, Mt)
		#x_rec_list,_= p4ip(yt, Mt)
		x_rec = x_rec_list[-1]
		#x_rec = x_rec_list
		x_rec = np.clip(x_rec.cpu().detach().numpy(),0,1)

	x_out = x_rec[0,0,:,:]
	x_out = x_out[H1:H1+H, W1:W1+W]
	return x_out


def gray_world_whitebalance(x_rgb):
    mean_channels = np.mean(x_rgb, axis=(0,1))
    for idx in range(3):
        x_rgb[:,:,idx] /= mean_channels[idx]
    return x_rgb


def rggb_to_rgb(rggb, H, W, mode='BGGR'):
    x = np.zeros([H,W], dtype=np.float32)
    
    x[0::2, 0::2] = rggb[0]
    x[1::2, 0::2] = rggb[1]
    x[0::2, 1::2] = rggb[2]
    x[1::2, 1::2] = rggb[3]
    min_x, max_x = np.min(np.ravel(x)), np.max(np.ravel(x))
    x1 = np.uint16((x - min_x)/(max_x - min_x) * (2**16 - 1))
    if mode == 'BGGR':
        x_rgb = cv.cvtColor( x1, cv.COLOR_BayerGR2RGB)
        x_rgb = x_rgb.astype('float32')*(max_x - min_x)/(2**16 - 1) + min_x
    if mode == 'RGGB':
        x_rgb = cv.cvtColor( x1, cv.COLOR_BayerRG2RGB)
        x_rgb = x_rgb.astype('float32')*(max_x - min_x)/(2**16 - 1) + min_x
    return x_rgb


def img_register(im_true, im_est):
	img1_color = im_true # Image to be aligned
	img2_color = im_est  # Reference image to which img1_color is aligned

	img1 = cv.cvtColor(img1_color, cv.COLOR_BGR2GRAY)
	img2 = cv.cvtColor(img2_color, cv.COLOR_BGR2GRAY)
	height, width = img2.shape

	# Create ORB detector with 5000 features.
	orb_detector = cv.ORB_create(5000)

	# Find keypoints and descriptors.
	# The first arg is the image, second arg is the mask
	#  (which is not reqiured in this case).
	kp1, d1 = orb_detector.detectAndCompute(img1, None)
	kp2, d2 = orb_detector.detectAndCompute(img2, None)

	# Match features between the two images.
	# We create a Brute Force matcher with
	# Hamming distance as measurement mode.
	matcher = cv.BFMatcher(cv.NORM_HAMMING, crossCheck = True)


	# Match the two sets of descriptors.
	matches = matcher.match(d1, d2)

	# Sort matches on the basis of their Hamming distance.
	#matches = list(matches)  # Convert tuple ? list
	matches = sorted(matches, key = lambda x: x.distance)  # same order; works when OpenCV returns a tuple

	# Take the top 90 % matches forward.
	matches = matches[:int(len(matches)*100)]
	no_of_matches = len(matches)

	# Define empty matrices of shape no_of_matches * 2.
	p1 = np.zeros((no_of_matches, 2))
	p2 = np.zeros((no_of_matches, 2))

	for i in range(len(matches)):
		p1[i, :] = kp1[matches[i].queryIdx].pt
		p2[i, :] = kp2[matches[i].trainIdx].pt

	# Find the homography matrix.
	homography, mask = cv.findHomography(p1, p2, cv.RANSAC)

	# Use this matrix to transform the
	# colored image wrt the reference image.
	transformed_img = cv.warpPerspective(img1_color, homography, (width, height))

	return transformed_img, img2_color


def change_whitebalance(img_src, img_target):        
    mean_src = np.mean(img_src, axis=(0,1))
    mean_target = np.mean(img_target, axis=(0,1))

    for idx in range(3):
        img_src[:,:,idx] = img_src[:,:,idx].astype(np.float32)*mean_target[idx]/mean_src[idx]
    return img_src, img_target
