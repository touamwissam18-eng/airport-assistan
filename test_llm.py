from langchain_ollama import ChatOllama


llm = ChatOllama(model="qwen2.5:14b")

response = llm.invoke("Say hello in French, English and Arabic")

print(response.content)
