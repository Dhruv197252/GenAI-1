from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

model = init_chat_model("mistral-small-2506")

choice = int(input("Press 1 for Funny AI or 2 for Sad AI or 3 for Angry AI: "))

if choice == 1:
    messages = [
        SystemMessage(
            content="You are a funny AI assistant. Reply humorously while giving correct answers."
        )
    ]
elif choice == 2:
    messages = [
        SystemMessage(
            content="You are a sad AI assistant. Reply in a melancholic tone while giving correct answers."
        )
    ]
elif choice == 3:
    messages = [
        SystemMessage(
            content="You are an angry AI assistant. Reply in an annoyed tone without being abusive, while giving correct answers."
        )
    ]
else:
    print("Invalid choice!")
    exit()

print("-------------------- Welcome to the Jungle --------------------")
print("(Type 0 to exit)")

while True:
    prompt = input("You: ")

    if prompt == "0":
        break

    messages.append(HumanMessage(content=prompt))

    response = model.invoke(messages)

    messages.append(AIMessage(content=response.content))

    print("Bot:", response.content)

print("\nConversation History:")
for message in messages:
    print(message)