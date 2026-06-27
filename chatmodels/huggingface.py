from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1"
    
)

model = ChatHuggingFace(llm=llm)

response = model.invoke("Write about federated learning")

print(response.content)