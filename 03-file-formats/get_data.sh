#!/bin/bash

mkdir -p data-formats/zip
cd data-formats/zip
wget http://cs231n.stanford.edu/tiny-imagenet-200.zip
cd ../..

mkdir -p data-formats/raw
unzip -q data-formats/zip/tiny-imagenet-200.zip -d data-formats/raw

# validation images come in one folder, with their classes in val_annotations.txt
# (one line per image: image file, class, bounding box);
# move them into one folder per class, as for the training images
VAL_DIR=data-formats/raw/tiny-imagenet-200/val
cat "$VAL_DIR/val_annotations.txt" | while read -r image_file class bounding_box; do
    mkdir -p "$VAL_DIR/$class"
    mv "$VAL_DIR/images/$image_file" "$VAL_DIR/$class/"
done
rmdir "$VAL_DIR/images"

