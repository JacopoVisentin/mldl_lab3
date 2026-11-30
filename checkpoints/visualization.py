import matplotlib.pyplot as plt


def plot_predictions(images, targets, predicted, class_ids):
    # Use the same channel means and standard deviations as the dataset transform.
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    fig, axes = plt.subplots(2, 2, figsize=(7, 7))
    for ax, image, true_idx, pred_idx in zip(
        axes.flat, images, targets.tolist(), predicted.tolist()
    ):
        image = (image * std + mean).clamp(0, 1)
        ax.imshow(image.permute(1, 2, 0).cpu())
        ax.set_title(f"True: {class_ids[true_idx]}\nPredicted: {class_ids[pred_idx]}")
        ax.axis("off")

    fig.tight_layout()
    plt.show()