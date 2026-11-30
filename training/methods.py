import torch
from tqdm import tqdm
from data import get_all_img_paths, openRR1K
from torch.utils.data import DataLoader
from unet import custom_unet
from pytorch_msssim import ssim
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

#params
learn_rate =  0.001
num_epochs = 20 #10
batch_size = 4
depths = [32, 64, 256, 512]
input_dim = 512
#globals
train_r_base_path = r""
train_c_base_path = r""
val_r_base_path = r""
val_c_base_path = r""
test_r_base_path = r""
test_c_base_path = r""
inf_path = r""

def masked_l1_loss(pred, target, mask):
    abs_diff = torch.abs(pred - target)
    # Broadcast mask across RGB channels
    masked_diff = abs_diff * mask
    valid_pixels = mask.sum() * pred.shape[1]
    loss = masked_diff.sum() / valid_pixels
    return loss

def masked_ssim_loss(pred, target, mask):
    losses = [] #here mask is a (B,1,H,W) tensor
    for i in range(pred.shape[0]): #iterate through each image in batch
        # Find valid image coordinates
        valid = torch.where(mask[i, 0] > 0) #mask[i,0] > 0 gives (H,W) boolean mask, then torch.where() on that returns tuple of 2 ID tensors
        #(row_idxs, col_idxs) ie indices of the positions at which mask is true
        h_min, h_max = valid[0].min(), valid[0].max()
        w_min, w_max = valid[1].min(), valid[1].max()

        # Crop away padding
        p = pred[i:i+1, :, h_min:h_max+1, w_min:w_max+1]
        t = target[i:i+1, :, h_min:h_max+1, w_min:w_max+1]

        similarity = ssim(p, t, data_range=1.0,size_average=True) #ssim of a single image pair
        losses.append(similarity) #change to (1-similarity) if you want to use this as a loss
    return torch.stack(losses).sum() # for now returning sum of SSIM across batch.....mean of (1-SSIM) across full batch


def train_and_evaluate(model, train_loader, val_loader, device, num_epochs):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr= learn_rate) 

    lowest_avg_val_loss = float('inf'); best_val_ssim = 0.0
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0; train_samples = 0
        for input, gt, mask in tqdm(train_loader, desc = f"Training Epoch {epoch+1}/{num_epochs}"):
            input = input.to(device) 
            gt = gt.to(device)
            mask = mask.to(device)
            optimizer.zero_grad()
            output = model(input)                
            loss = masked_l1_loss(output, gt, mask)
            loss.backward()
            optimizer.step()
            train_loss = train_loss + (loss.item() * input.shape[0])
            train_samples = train_samples + input.shape[0]
        #validation
        model.eval()
        val_loss_sum = 0 ; ssim_sum = 0 #across all batches in val set
        val_samples = 0
        with torch.no_grad():
            for input, gt, mask in tqdm(val_loader, desc = "Validation"):
                input = input.to(device)
                gt = gt.to(device)
                mask = mask.to(device)
                output = model(input)    
                loss = masked_l1_loss(output, gt, mask)
                val_loss_sum = val_loss_sum + (loss.item() * input.shape[0])
                val_samples = val_samples + input.shape[0]
                ssim_sum = ssim_sum + masked_ssim_loss(output, gt, mask).item()
        avg_val_loss_per_batch = val_loss_sum / val_samples
        avg_ssim = ssim_sum / val_samples
        if avg_val_loss_per_batch < lowest_avg_val_loss:
            best_val_ssim = avg_ssim #ssim of the epoch with lowest val L1 loss
            lowest_avg_val_loss = avg_val_loss_per_batch
            torch.save(model.state_dict(), "./weights/best_unet_weights.pt") 
        print(f"For epoch {epoch+1}/{num_epochs} Avg Train L1 Loss = {train_loss/train_samples : .4f}")
        print(f"For epoch {epoch+1}/{num_epochs} Avg Val L1 Loss = {avg_val_loss_per_batch : .4f}      Avg Val SSIM  : {avg_ssim : .4f}")
        #NOTE : all the average metrics here are averages of the per-batch metrics for the given epoch
        
    torch.save({"epoch" : epoch, "model_weights" : model.state_dict(), "best_val_ssim" : best_val_ssim, "best_val_loss" : lowest_avg_val_loss}, "./weights/final_unet_weights.pt") 
    #have saved 0-indexing based epoch
    print("Training of UNET Complete.....")


def test(model, device, test_loader):
    model.load_state_dict(torch.load("./weights/best_unet_weights.pt", map_location=device)) #best val weights loaded
    model = model.to(device)
    model.eval()
    test_loss_sum = 0 ; ssim_sum = 0 ; test_samples = 0
    with torch.no_grad():
        for input, gt, mask in tqdm(test_loader, desc = "Testing"):
            input = input.to(device)
            gt = gt.to(device)
            mask = mask.to(device)
            output = model(input)    
            loss = masked_l1_loss(output, gt, mask)
            test_loss_sum = test_loss_sum + (loss.item() * input.shape[0])
            ssim_sum = ssim_sum + masked_ssim_loss(output, gt, mask).item()
            test_samples = test_samples + input.shape[0]
    print(f"Avg Test L1 Loss across batches = {(test_loss_sum/test_samples) : .4f}")
    print(f"Avg Test SSIM across batches  : {(ssim_sum / test_samples) : .4f}")


def inference(model, device, inf_path, input_dim):
    model.load_state_dict(torch.load("./weights/best_unet_weights.pt", map_location=device)) #best val weights loaded
    model = model.to(device)
    count = 1
    print("Running Inference......")
    with torch.no_grad():
        for img in os.listdir(inf_path):
            img_path = os.path.join(inf_path, img)
            img_bgr = cv2.imread(img_path) #(H,W,C) numpy array BGR

            H_img,W_img = img_bgr.shape[:2]
            scale_factor = min(input_dim / H_img, input_dim / W_img)
            scaled_h,scaled_w = round(scale_factor*H_img), round(scale_factor*W_img)
            if scale_factor < 1:  #downsampling
                img_bgr = cv2.resize(img_bgr, (scaled_w, scaled_h), interpolation = cv2.INTER_AREA)
            else: #upsampling
                img_bgr = cv2.resize(img_bgr, (scaled_w, scaled_h), interpolation = cv2.INTER_LINEAR)

            pad_h = input_dim - scaled_h
            pad_w = input_dim - scaled_w
            top = pad_h // 2
            bottom = pad_h - top
            left = pad_w // 2
            right = pad_w - left

            #binary mask creation
            mask = torch.zeros((1, input_dim, input_dim)) #added 1 for broadcasting along C dim
            mask[:, top:top+scaled_h, left:left+scaled_w] = 1 #mark non-padded regions 

            padded_img_arr = cv2.copyMakeBorder(img_bgr, top, bottom, left, right, borderType= cv2.BORDER_CONSTANT, value = (0,0,0))
            input_tensor = torch.from_numpy(cv2.cvtColor(padded_img_arr, cv2.COLOR_BGR2RGB))
            input_tensor = input_tensor.permute(2, 0, 1).float() / 255.0    #(H,W,C) tensor -> (C,H,W) + normalization to [0,1] range
            input_tensor = input_tensor.unsqueeze(0).to(device) #add dummy batch dimension (B,C,H,W) for model

            output = model(input_tensor)
            output = output.cpu()

            valid = torch.where(mask[0] > 0) #mask[i,0] > 0 gives (H,W) boolean mask, then torch.where() on that returns tuple of 2 ID tensors
            #(row_idxs, col_idxs) ie indices of the positions at which mask is true
            h_min, h_max = valid[0].min(), valid[0].max()
            w_min, w_max = valid[1].min(), valid[1].max()

            # Crop away padding
            cropped_pred = output[0, :, h_min:h_max+1, w_min:w_max+1] #(now (C,H,W))
            img_arr = cropped_pred.detach().permute(1, 2, 0).numpy() #(H, W, C)

            #rescale back
            if scale_factor > 1:  #downsampling now to get back from upsampled prediction
                img_arr = cv2.resize(img_arr, (scaled_w, scaled_h), interpolation = cv2.INTER_AREA)
            else: #upsampling
                img_arr = cv2.resize(img_arr, (scaled_w, scaled_h), interpolation = cv2.INTER_LINEAR)

            final_pred = np.clip(img_arr, 0, 1)
            # Convert [0,1] -> [0,255] and float -> uint8
            final_pred = (final_pred * 255).astype(np.uint8)
            final_pred = cv2.cvtColor(final_pred, cv2.COLOR_RGB2BGR) # Convert RGB -> BGR for OpenCV
            # Save prediction
            save_path = os.path.join("./predictions", f"pred_{count}.jpg")
            cv2.imwrite(save_path, final_pred)
            count = count + 1


  




def main():
    model = custom_unet(depths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_imgs_r = get_all_img_paths(train_r_base_path)
    train_imgs_c = get_all_img_paths(train_c_base_path)
    val_imgs_r = get_all_img_paths(val_r_base_path)
    val_imgs_c = get_all_img_paths(val_c_base_path)
    test_imgs_r = get_all_img_paths(test_r_base_path)
    test_imgs_c = get_all_img_paths(test_c_base_path)

    assert train_imgs_r == train_imgs_c
    assert val_imgs_r == val_imgs_c
    assert test_imgs_r == test_imgs_c

    train_dataset = openRR1K(train_imgs_r, train_imgs_c, train_r_base_path, train_c_base_path, input_dim)
    val_dataset = openRR1K(val_imgs_r, val_imgs_c, val_r_base_path, val_c_base_path, input_dim)
    test_dataset = openRR1K(test_imgs_r, test_imgs_c, test_r_base_path, test_c_base_path, input_dim)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    train_and_evaluate(model, train_loader, val_loader, device, num_epochs)
    test(model, device, test_loader)

    #run inference
    inference(model, device, inf_path, input_dim)

if __name__ == "__main__":
    main()


"""
Training Results
1. Num epochs = 10 ; lr = 0.001
Best Val Avg SSIM : 0.9225 (in ep9) [0.7758 (ep1), 0.9208 (ep10)]
Avg L1 loss transition across training : [0.0913 (ep1), 0.0426 (ep10)]

Final Test (using best val weights):
Avg Test L1 Loss  =  0.0451
Avg Test SSIM  =  0.9135

2. Num epochs = 20 ; lr = 0.0002
Best Val Avg SSIM : 0.9198 (in ep20) [0.6963 (ep1), 0.9198 (ep20)]
Avg L1 loss transition across training : [0.1117 (ep1), 0.0417 (ep20)]

Final Test (using best val weights)
Avg Test L1 Loss across batches =  0.0440
Avg Test SSIM across batches  :  0.9105


"""