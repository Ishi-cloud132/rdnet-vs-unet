import torch
import torch.nn as nn
import os

from torch.utils.data import Dataset
import cv2

def get_all_img_paths(base_folder_path):
    return sorted(os.listdir(base_folder_path)) #list of all file names present inside

class openRR1K(Dataset):
    def __init__(self, image_paths, gt_paths, base_img_path, base_gt_path, input_dim):
        self.image_paths = image_paths
        self.gt_paths = gt_paths
        self.base_img_path = base_img_path
        self.base_gt_path = base_gt_path
        self.input_dim = input_dim

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = os.path.join(self.base_img_path, self.image_paths[idx])
        img_bgr = cv2.imread(img_path) #(H,W,C) numpy array BGR
        gt_path = os.path.join(self.base_gt_path, self.gt_paths[idx])
        gt_bgr = cv2.imread(gt_path) #(H,W,C) numpy array BGR

        H_img,W_img = img_bgr.shape[:2]
        scale_factor = min(self.input_dim / H_img, self.input_dim / W_img)
        scaled_h,scaled_w = round(scale_factor*H_img), round(scale_factor*W_img)
        if scale_factor < 1:  #downsampling
            img_bgr = cv2.resize(img_bgr, (scaled_w, scaled_h), interpolation = cv2.INTER_AREA)
            gt_bgr = cv2.resize(gt_bgr, (scaled_w, scaled_h), interpolation = cv2.INTER_AREA)
        else: #upsampling
            img_bgr = cv2.resize(img_bgr, (scaled_w, scaled_h), interpolation = cv2.INTER_LINEAR)
            gt_bgr = cv2.resize(gt_bgr, (scaled_w, scaled_h), interpolation = cv2.INTER_LINEAR)   

        #general padding
        pad_h = self.input_dim - scaled_h
        pad_w = self.input_dim - scaled_w
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        #binary mask creation
        mask = torch.zeros((1, self.input_dim, self.input_dim)) #added 1 for broadcasting along C dim
        mask[:, top:top+scaled_h, left:left+scaled_w] = 1 #mark non-padded regions 

        padded_img_arr = cv2.copyMakeBorder(img_bgr, top, bottom, left, right, borderType= cv2.BORDER_CONSTANT, value = (0,0,0))
        padded_gt_arr = cv2.copyMakeBorder(gt_bgr, top, bottom, left, right, borderType= cv2.BORDER_CONSTANT, value = (0,0,0))
            
        input_tensor = torch.from_numpy(cv2.cvtColor(padded_img_arr, cv2.COLOR_BGR2RGB))
        gt_tensor = torch.from_numpy(cv2.cvtColor(padded_gt_arr, cv2.COLOR_BGR2RGB))

        input_tensor = input_tensor.permute(2, 0, 1).float() / 255.0    #(H,W,C) tensor -> (C,H,W) + normalization to [0,1] range
        gt_tensor = gt_tensor.permute(2, 0, 1).float() / 255.0
        return input_tensor, gt_tensor, mask
            
        

# ------------------
# Dimension analysis
# train_path = r"..."
# h, w = [], []
# for img in os.listdir(train_path):
#     path = os.path.join(train_path, img)
#     img_obj = Image.open(path).convert("RGB")
#     h.append(img_obj.height), w.append(img_obj.width)
    
# minh = min(h) ; maxh = max(h)
# minw = min(w) ; maxw = max(w)
# print(f"Height -> Min : {minh}  Max : {maxh}    Avg : {sum(h)/len(h)}")
# print(f"Width  -> Min : {minw}  Max : {maxw}    Avg : {sum(w)/len(w)}")

# Height -> Min : 352  Max : 4608    Avg : 920.21375
# Width  -> Min : 430  Max : 4080    Avg : 927.12375
# ------------------
