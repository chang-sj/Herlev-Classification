import torch
import torch.nn as nn
import torch.nn.functional as F
import glob
import os
import numpy as np
import cv2


def _model_device(net):
    return next(net.parameters()).device


def _resize_inputs(imgs, size):
    return F.interpolate(
        imgs,
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    )


def _resize_masks(masks, size, num_classes=4):
    masks = F.interpolate(
        masks.unsqueeze(1).float(),
        size=(size, size),
        mode="nearest",
    ).squeeze(1).long()
    return masks.clamp_(0, num_classes - 1)


def _prepare_batch(imgs, masks, size, device, num_classes=4):
    imgs = _resize_inputs(imgs, size).to(device, non_blocking=True)
    masks = _resize_masks(masks, size, num_classes).to(device, non_blocking=True)
    return imgs, masks


def get_predictions(output_batch):
    return output_batch.argmax(dim=1)
	
def error(preds, targets):
    assert preds.size() == targets.size()
    bs,h,w = preds.size()
    n_pixels = bs*h*w
    # n_pixels = 1
    incorrect = preds.ne(targets).cpu().sum().numpy()
    err = incorrect/n_pixels
    # print(incorrect,n_pixels,err)
    # return round(err,5)
    return err
	
def train_net(net, dataset, criterion, optimizer, EE_size, device=None, num_classes=4):
    if device is None:
        device = _model_device(net)
    net.train()
    trn_loss = 0.0
    trn_error = 0.0
    dice_total = 0.0

    for data in dataset:
        imgs, true_masks = data[0], data[1]
        imgs, true_masks = _prepare_batch(imgs, true_masks, EE_size, device, num_classes)

        optimizer.zero_grad(set_to_none=True)
        masks_pred = net(imgs)
        pred = get_predictions(masks_pred)
        loss = criterion(masks_pred, true_masks)

        loss.backward()
        optimizer.step()

        dice_total += DiceLoss(true_masks.detach().cpu(), pred.detach().cpu())
        trn_loss += loss.item()
        trn_error += error(pred.detach().cpu(), true_masks.detach().cpu())

    n = max(len(dataset), 1)
    return trn_loss / n, trn_error / n, dice_total / n


def eval_net(net, test_loader, criterion, EE_size, device=None, num_classes=4):
    if device is None:
        device = _model_device(net)
    net.eval()
    test_loss = 0.0
    test_error = 0.0
    dice_total = 0.0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = _prepare_batch(data, target, EE_size, device, num_classes)
            output = net(data)
            pred = get_predictions(output)
            dice_total += DiceLoss(target.cpu(), pred.cpu())
            test_loss += criterion(output, target).item()
            test_error += error(pred.cpu(), target.cpu())

    n = max(len(test_loader), 1)
    return test_loss / n, test_error / n, dice_total / n

def save_weights(WEIGHTS_PATH,model, epoch, loss, err):
    # weights_fname = 'weights-%d-%.3f-%.3f-%.4f.pth' % (epoch, loss, err, dice)
    # weights_fpath = os.path.join(WEIGHTS_PATH, weights_fname)
    name = str(WEIGHTS_PATH) + '/' + str(epoch) + '_' + str(round(loss,5)) + '_' + str(round(err,5)) + '_model.pkl'
    print(name)
    torch.save(model, name)
    # torch.save({
def save_weights_dice(WEIGHTS_PATH,model, epoch, loss, err, dice, EE):
    # weights_fname = 'weights-%d-%.3f-%.3f-%.4f.pth' % (epoch, loss, err, dice)
    # weights_fpath = os.path.join(WEIGHTS_PATH, weights_fname)
    name = str(WEIGHTS_PATH) + '/' + 'PG_' + str(EE) + '_' + str(epoch) + '_' + str(round(loss,5)) + '_' + str(round(err,5)) + '_' + str(round(dice,5))  + '_model.pkl'
    print(name)
    torch.save(model, name)
    # torch.save({
            # 'startEpoch': epoch,
            # 'loss':loss,
            # 'error': err,
            # 'acc': 1-err,
            # 'state_dict': model.state_dict()
        # }, weights_fpath)
    # shutil.copyfile(weights_fpath, WEIGHTS_PATH+'latest.th')

def adjust_learning_rate(lr, decay, optimizer, cur_epoch, n_epochs):
    """Sets the learning rate decayed by `decay` every `n_epochs`."""
    new_lr = lr * (decay ** (cur_epoch // n_epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr
    print('current LR:', new_lr)

def view_sample_predictions(model, loader, FILE_test_imgs_original, pred_dir, EE_size, device=None, num_classes=4):
    if device is None:
        device = _model_device(model)
    model.eval()
    DICE = 0.0
    os.makedirs(pred_dir, exist_ok=True)
    i = 0

    with torch.no_grad():
        for data in loader:
            inputs, targets = data[0], data[1]
            inputs, targets = _prepare_batch(inputs, targets, EE_size, device, num_classes)
            output = model(inputs)
            pred = get_predictions(output)

            for i_st in range(pred.shape[0]):
                pred_np = pred[i_st].cpu().numpy().astype("uint8")
                cv2.imwrite(os.path.join(pred_dir, "%04d_prediction.png" % i), pred_np * 80)
                cv2.imwrite(os.path.join(pred_dir, "%04d_class.png" % i), pred_np)
                i += 1

            DICE += DiceLoss(targets.cpu(), pred.cpu())

    return DICE / max(len(loader), 1)
def calculateDice(pred_dir, true_dir):	
    print('pred_dir, true_dir',pred_dir, true_dir)
    imgNumber = len(glob.glob(pred_dir + "*.png"))
    # print(imgNumber)
    dice = 0
    iou = 0
    for files in glob.glob(pred_dir + "*.png"):
    	up = 0
    	down = 0 
    	img_pred = cv2.imread(files,0)/80
    	# print('pred:',files)
    	file = files[-27:]
    	# print('true file:', true_dir+file)
    	img_true = cv2.imread(true_dir+file,0)/80
    	# print(np.max(img_true),np.max(img_pred))
    	height = img_true.shape[0]
    	width = img_true.shape[1]
    	new_masks_look = np.empty((height,width,3))
    	for j in range(height):
    		for k in range(width):
    			if img_pred[j][k]>1 and img_true[j][k]>1:
    				up = up +1
    			else:
    				pass
    			if img_pred[j][k]>1:
    				down = down +1
    			else:
    				pass
    			if img_true[j][k]>1:
    				down = down +1
    			else:
    				pass
    	dice_value = 2*up/down
    	# print(file,dice_value)
    	dice = dice + dice_value 
    	Jaccard_value = up/(down-up)
    	iou=iou+Jaccard_value
    dice = dice/imgNumber
    # print('dice ave:',dice/imgNumber)#,Jaccard_value)
    # print('iou ave:',iou/imgNumber)#,Jaccard_value)
    return dice
	
def DiceLoss(pred, target):
    N = target.shape[0]
    # pred = pred.view(N, -1)
    # target = target.view(N, -1)
    pred, target = pred.data.cpu().numpy(), target.data.cpu().numpy()
    # pred = pred.squeeze(dim=1)
    
    pred[pred <= 1] = 0
    pred[pred > 1] = 1
    
    target[target <= 1] = 0
    target[target > 1] = 1
    # print('pred, masks',  pred.shape, target.shape)
    dice = 2 * (pred * target).sum(1).sum(1) / (pred.sum(1).sum(1) + target.sum(1).sum(1) + 1e-5)
    dice = dice.sum() / N
    # 返回的是dice距离
    return dice

class DiceLoss_23(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, EE):
        size = 4 * 2 ** (EE - 1)
        classnum = 4
        # 首先将金标准拆开
        target_copy = torch.zeros((target.size(0), classnum, size, size))
        print('1',target_copy.shape)
        # print('1',target.size(0))
        for index in range(1, classnum + 1):
            temp_target = torch.zeros(target.size())
            # print('1',temp_target.shape)
            temp_target[target == index] = 1
            target_copy[:, index - 1, :, :, :] = temp_target
            # target_copy: (B, 2, 20, 256, 256)
			
        target_copy = target_copy.cuda()
        dice = 0.0

        dice_L = 2 * (pred[:, 1, :, :, :] * target_copy[:, 1 - 1, :, :, :]).sum(dim=1).sum(dim=1).sum(dim=1) / (pred[:, 1, :, :, :].pow(2).sum(dim=1).sum(dim=1).sum(dim=1) + target_copy[:, 1 - 1, :, :, :].pow(2).sum(dim=1).sum(dim=1).sum(dim=1) + 1e-10)
        dice_T = (2 * (pred[:, 2, :, :, :] * target_copy[:, 2 - 1, :, :, :]).sum(dim=1).sum(dim=1).sum(dim=1) + 1e-10) / (pred[:, 2, :, :, :].pow(2).sum(dim=1).sum(dim=1).sum(dim=1) + target_copy[:, 2 - 1, :, :, :].pow(2).sum(dim=1).sum(dim=1).sum(dim=1) + 1e-10)
        dice = 0.2 * dice_L + 1.8 * dice_T ###256  more attention to Tumor
        dice /= classnum
		
        # 返回的是dice距离
        # return (1 - dice).mean(),int(dice_L.mean().data.cpu().numpy()* 1000)/1000.0,int(dice_T.mean().data.cpu().numpy() * 1000)/1000.0
        return (1 - dice).mean(),dice_L.mean().data.cpu().numpy(),dice_T.mean().data.cpu().numpy()
def resize(images, EE):
        x = 7
        if EE >= x:
            EE = x
        return F.adaptive_avg_pool2d(images, 8 * 2 ** (EE - 1))
        # return images
def weights_init(m):
    if type(m) == nn.Conv2d or type(m) == nn.ConvTranspose2d:
        nn.init.xavier_normal_(m.weight.data)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif type(m) == nn.BatchNorm2d:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.constant_(m.bias, 0)

def weight_transform(pretrained_dict,pretrained_dict0, EE):		             
    if EE == 7:
        print('7')
        pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    if EE == 6:
        print('6')
        pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']

    if EE == 5:
        print('5')
        pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    if EE == 4:
        print('4')
        pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    if EE == 3:
        print('3')
        pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    if EE == 2:
        print('E = 2')
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.bias']
		
        pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    return pretrained_dict
	
def weight_transform_new(pretrained_dict,pretrained_dict0, EE):		             
    if EE == 7:
        print('7')
        # pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        # pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        # pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        # pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    if EE == 6:
        print('6')
        # pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        # pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        # pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        # pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']

    if EE == 5:
        print('5')
        # pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        # pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        # pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        # pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    if EE == 4:
        print('4')
        # pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        # pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.3.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.3.model.5.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        # pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        # pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    if EE == 3:
        print('3')
        # pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        # pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.3.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.3.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.model.3.bias']
        pretrained_dict['module.model.model.1.model.3.model.5.weight'] = pretrained_dict0['module.model.model.1.model.5.weight']
        pretrained_dict['module.model.model.1.model.3.model.5.bias'] = pretrained_dict0['module.model.model.1.model.5.bias']
        # pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        # pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    if EE == 2:
        print('E = 2')
        pretrained_dict['module.model.model.1.model.3.model.1.weight'] = pretrained_dict0['module.model.model.1.model.1.weight']
        pretrained_dict['module.model.model.1.model.3.model.1.bias'] = pretrained_dict0['module.model.model.1.model.1.bias']
        pretrained_dict['module.model.model.1.model.3.model.3.weight'] = pretrained_dict0['module.model.model.1.model.3.weight']
        pretrained_dict['module.model.model.1.model.3.model.3.bias'] = pretrained_dict0['module.model.model.1.model.3.bias']
		
        # pretrained_dict['module.model.model.0.weight'] = pretrained_dict0['module.model.model.0.weight']
        # pretrained_dict['module.model.model.0.bias'] = pretrained_dict0['module.model.model.0.bias']
        # pretrained_dict['module.model.model.3.weight'] = pretrained_dict0['module.model.model.3.weight']
        # pretrained_dict['module.model.model.3.bias'] = pretrained_dict0['module.model.model.3.bias']
    return pretrained_dict
	
def weight_transform_MC(pretrained_dict,pretrained_dict0, EE):		             
    if EE == 7:
        print('7')
        # pretrained_dict[''] = pretrained_dict0['']
        pretrained_dict['module.model.model.3.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.4.model.5.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.5.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.4.model.5.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.5.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.4.model.7.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.7.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.4.model.7.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.7.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.8.bias']
        
        
    if EE == 6:
        print('6')
        # pretrained_dict[''] = pretrained_dict0['']
        pretrained_dict['module.model.model.3.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.5.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.5.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.5.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.5.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.7.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.7.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.4.model.7.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.4.model.7.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.8.bias']

    if EE == 5:
        print('5')
		
        pretrained_dict['module.model.model.3.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.5.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.5.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.5.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.5.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.7.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.7.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.4.model.7.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.4.model.7.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.8.bias']
        
    if EE == 4:
        print('4')
        pretrained_dict['module.model.model.3.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.5.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.5.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.5.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.5.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.7.weight'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.7.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.4.model.7.bias'] = pretrained_dict0['module.model.model.3.model.4.model.4.model.7.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.4.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.4.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.4.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.4.model.8.bias']
        pretrained_dict['module.model.model.3.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.8.bias']
        
    if EE == 3:
        print('3')
        
        pretrained_dict['module.model.model.3.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.4.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.4.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.4.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.4.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.5.weight'] = pretrained_dict0['module.model.model.3.model.4.model.5.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.5.bias'] = pretrained_dict0['module.model.model.3.model.4.model.5.bias']
        pretrained_dict['module.model.model.3.model.4.model.4.model.7.weight'] = pretrained_dict0['module.model.model.3.model.4.model.7.weight']
        pretrained_dict['module.model.model.3.model.4.model.4.model.7.bias'] = pretrained_dict0['module.model.model.3.model.4.model.7.bias']
        pretrained_dict['module.model.model.3.model.4.model.6.weight'] = pretrained_dict0['module.model.model.3.model.6.weight']
        pretrained_dict['module.model.model.3.model.4.model.6.bias'] = pretrained_dict0['module.model.model.3.model.6.bias']
        pretrained_dict['module.model.model.3.model.4.model.8.weight'] = pretrained_dict0['module.model.model.3.model.8.weight']
        pretrained_dict['module.model.model.3.model.4.model.8.bias'] = pretrained_dict0['module.model.model.3.model.8.bias']
    if EE == 2:
        print('E = 2')
        pretrained_dict['module.model.model.3.model.4.model.1.weight'] = pretrained_dict0['module.model.model.3.model.1.weight']
        pretrained_dict['module.model.model.3.model.4.model.1.bias'] = pretrained_dict0['module.model.model.3.model.1.bias']
        pretrained_dict['module.model.model.3.model.4.model.3.weight'] = pretrained_dict0['module.model.model.3.model.3.weight']
        pretrained_dict['module.model.model.3.model.4.model.3.bias'] = pretrained_dict0['module.model.model.3.model.3.bias']
        pretrained_dict['module.model.model.3.model.4.model.5.weight'] = pretrained_dict0['module.model.model.3.model.5.weight']
        pretrained_dict['module.model.model.3.model.4.model.5.bias'] = pretrained_dict0['module.model.model.3.model.5.bias']
        pretrained_dict['module.model.model.3.model.4.model.7.weight'] = pretrained_dict0['module.model.model.3.model.7.weight']
        pretrained_dict['module.model.model.3.model.4.model.7.bias'] = pretrained_dict0['module.model.model.3.model.7.bias']

    return pretrained_dict
	
def weight_transform_BN_MP(pretrained_dict,pretrained_dict0, EE):		             
    Keys0 = []
    Values0 = []
    for k, v in pretrained_dict0.items():
        Keys0.append(k)
        Values0.append(v)
    Keys1 = []
    Values1 = []
    for k, v in pretrained_dict.items():
        Keys1.append(k)
        Values1.append(v)
    # print('1', len(Keys0),len(Keys0))
    if EE == 2:
        print('2')
        for i in range(14,42):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    if EE == 3:
        print('3')
        for i in range(14,70):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    if EE == 4:
        print('4')
        for i in range(14,98):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    if EE == 5:
        print('5')
        for i in range(14,126):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    if EE == 6:
        print('6')
        for i in range(14,154):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    if EE == 7:
        print('7')
        for i in range(14,182):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    # return pretrained_dict
    return pretrained_dict
	
def weight_transform_256(pretrained_dict,pretrained_dict0, EE):		             
    Keys0 = []
    Values0 = []
    for k, v in pretrained_dict0.items():
        Keys0.append(k)
        Values0.append(v)
    Keys1 = []
    Values1 = []
    for k, v in pretrained_dict.items():
        Keys1.append(k)
        Values1.append(v)
    # print('1', len(Keys0),len(Keys0))
    if EE == 2:
        print('2')
        for i in range(14,42):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    if EE == 3:
        print('3')
        for i in range(14,70):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    if EE == 4:
        print('4')
        for i in range(14,98):
            pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    # if EE == 5:
        # print('5')
        # for i in range(14,126):
            # pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    # if EE == 6:
        # print('6')
        # for i in range(14,154):
            # pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    # if EE == 7:
        # print('7')
        # for i in range(14,182):
            # pretrained_dict[str(Keys1[i + 14])] = pretrained_dict0[str(Keys0[i])]
    # return pretrained_dict
    return pretrained_dict