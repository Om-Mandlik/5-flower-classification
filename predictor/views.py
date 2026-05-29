from django.shortcuts import render
from django.core.files.storage import FileSystemStorage

import tensorflow as tf
import numpy as np
from PIL import Image
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

model = tf.keras.models.load_model("flower_model.keras")

class_names = [
    'daisy',
    'dandelion',
    'roses',
    'sunflowers',
    'tulips'
]

def predict_image(img_path):

    img = Image.open(img_path).resize((150,150))

    img_array = np.array(img)

    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    score = tf.nn.softmax(prediction[0])

    predicted_class = class_names[np.argmax(score)]

    confidence = round(100 * np.max(score), 2)

    return predicted_class, confidence

def home(request):

    prediction = None

    if request.method == 'POST' and request.FILES['image']:

        image = request.FILES['image']

        fs = FileSystemStorage()

        filename = fs.save(image.name, image)

        filepath = fs.path(filename)

        flower, confidence = predict_image(filepath)

        prediction = f"{flower} ({confidence}%)"

    return render(
        request,
        'index.html',
        {'prediction': prediction}
    )