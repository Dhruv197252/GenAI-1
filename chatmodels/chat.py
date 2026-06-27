# import os
# from dotenv import load_dotenv
# from langchain.chat_models import init_chat_model
# # from langchain_google_genai import ChatGoogleGenerativeAI

# load_dotenv()



# model = init_chat_model("google_genai:gemini-2.5-flash-lite")

# response = model.invoke("Write about federated learning")
# print(response.content)

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
# from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()



model = init_chat_model("mistral-small-2506")

response = model.invoke("Write about federated learning")
print(response.content)
