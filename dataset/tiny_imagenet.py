import os
import shutil
import torch
from torchvision.datasets import ImageFolder
import torchvision.transforms as T


def get_dataloader(dataset_home_dir: str = '..', batch_size: int = 32):

    # run validation folder prep if needed only

    # runs the database setup only the first time, then doesn't run it anymore
    if os.path.isdir(os.path.join(dataset_home_dir, "tiny-imagenet-200/val/images")):
        with open(os.path.join(dataset_home_dir,'tiny-imagenet-200/val/val_annotations.txt')) as f:
            for line in f:
                fn, cls, *_ = line.split('\t')
                os.makedirs(os.path.join(dataset_home_dir, 'tiny-imagenet-200/val/', cls), exist_ok=True)
                shutil.copyfile(os.path.join(dataset_home_dir, 'tiny-imagenet-200/val/images/', fn), os.path.join(dataset_home_dir, 'tiny-imagenet-200/val/', cls, fn))
        shutil.rmtree(os.path.join(dataset_home_dir, 'tiny-imagenet-200/val/images'))

    


    # set up transfroms and ImageFolder
    # this is what happens when dataset loads an image
    transform = T.Compose([
        T.Resize((224, 224)),  # Resize to fit the input dimensions of the network
        T.ToTensor(), # get a 3*224*224 size tensor with 3 the rgb values of each of the 224*224 pixels
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # standard values used for this transformation found in scripture
    ])

    # sets up the training dataset so that each subfolder is a class which contains all the photos of elements of that class
    # for example, the first subfolder becomes the class n01443537 which contains pictures of fish
    # the validation dataset is similar but obviously the pictures are mixed together in a single folder and
    # their true labels are specified in a separate text file (this is whqt the file read function does at the top)
    tiny_imagenet_dataset_train = ImageFolder(root=os.path.join(dataset_home_dir, 'tiny-imagenet-200/train'), transform=transform)
    tiny_imagenet_dataset_val = ImageFolder(root=os.path.join(dataset_home_dir, 'tiny-imagenet-200/val'), transform=transform)
    print(f"Length of train dataset: {len(tiny_imagenet_dataset_train)}")
    print(f"Length of val dataset: {len(tiny_imagenet_dataset_val)}")



    # create and run train_loader and val_loader
    # The following code also checks the number of samples per class
    # from collections import Counter
    # class_counts = Counter([target for _, target in tiny_imagenet_dataset_val])
    # for class_label, count in class_counts.items():
    #     print(f"Class {class_label}: {count} entries")


    # groups examples returned by ImageFolder into batches, so here we have two objects of sizes (32*3*224*224)
    # or 32 images of 3 colour channels and 224*224 dimensions each
    train_loader = torch.utils.data.DataLoader(tiny_imagenet_dataset_train, batch_size=batch_size, shuffle=True, num_workers=8)
    val_loader = torch.utils.data.DataLoader(tiny_imagenet_dataset_val, batch_size=batch_size, shuffle=False)


    return train_loader, val_loader



