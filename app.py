from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import AIMessage,HumanMessage,SystemMessage
from dotenv import load_dotenv
import gradio as gr

import cv2
import tensorflow as tf
load_dotenv()
global messages

predicted_category = "NA"
messages = [SystemMessage(content="You should provide assistance for Sugarcane crop health. Provide short and simple responses")]


def cb(msg, history):
    global messages

    # if len(messages)==2:
    #     return "Detect condition of Crop is {}".format(predicted_category)
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.0-flash")

    messages.append(HumanMessage(msg))
    response = llm.invoke(messages).content
    messages.append(AIMessage(response))
    # print(messages)
    return response

chatbotUI = gr.ChatInterface(cb, title="Sugarcane Health ChatBot", autoscroll=False)

import gdown
import os

# Google Drive file ID

output_file = "DenseNetSugarcane.keras"

# Check if file exists to avoid re-downloading
if not os.path.exists(output_file):
    gdown.download(f"https://drive.google.com/file/d/1FtLiFjOmYpl0k3NRuBHEUqJeClnZBNrk/view?usp=drive_link", output_file, quiet=True, fuzzy=True)

# import keras
# model = keras.saving.load_model(r"C:\Sumeet\PycharmProject\Deploy\res\DenseNetSugarcane.keras")
model = tf.keras.models.load_model(output_file)
# model = keras.models.load_model(filepath=)


labelmappings = {0: 'BacterialBlights',
 1: 'Healthy',
 2: 'Mosaic',
 3: 'RedRot',
 4: 'Rust',
 5: 'Yellow'}



def image_predict(image):
    image = cv2.resize(image,(224,224))
    image = image/255.
    image = image.reshape(1,224,224,3)

    predictions = model.predict(image)
    predictions.round(4)
    label_code = predictions.argmax()
    confidence = round((predictions.tolist())[0][label_code],4)
    global predicted_category
    predicted_category = labelmappings[label_code]
    messages.append(SystemMessage("Detected condition of Sugarcane plant {}".format(predicted_category)))
    return labelmappings[label_code],f"{confidence *100}%"




# gr.Blocks(theme=gr.themes.Soft())

CNNpredictorUI = gr.Interface(
    fn=image_predict,
    inputs=gr.Image(label="Sugarcane Leaf Image", height=550),
    outputs=[gr.Label(label="Disease Category"),gr.Label(label="Confidence")]
)



demo = gr.TabbedInterface([CNNpredictorUI,chatbotUI], tab_names=["Disease Predictor","ChatBot"],title="Sugarcane Assistant")

demo.launch()

