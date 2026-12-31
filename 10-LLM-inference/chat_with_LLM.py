import httpx
import sys
import os
from openai import OpenAI

def main():
    # 1. Automatically find the socket file and set up the connection
    socket_path = f"/tmp/vllm-{os.environ.get('SLURM_JOB_ID')}.sock"
    if not os.path.exists(socket_path):
        print(f"Error: Socket not found at {socket_path}")
        sys.exit(1)

    transport = httpx.HTTPTransport(uds=socket_path)

    client = OpenAI(
        base_url="http://localhost/v1",
        api_key="token-ignored",
        http_client=httpx.Client(transport=transport)
    )

    # 2. Ask the server which model it is running
    model = client.models.list().data[0].id

    # 3. Initialize "messages" list which is the LLM's 'memory' of the conversation
    messages = [
        {"role": "system", "content": "You are a helpful and concise AI assistant."}
    ]

    print(f"--- Chat with {model} started (Type 'quit' or 'exit' to stop) ---")

    # 4. Start the chat
    while True:
        # Get input from the user
        user_input = input("\nUser: ")
        if user_input.lower() in ["quit", "exit"]:
            break

        # Add the user's message to the memory
        messages.append({"role": "user", "content": user_input})

        # Send a request to the LLM
        # You can change hyperparameters here
        response = client.chat.completions.create(
            model=model,
            messages=messages, # Sends the full history
            #max_completion_tokens=8192, # Uncomment to set the max length of the LLM's output
            #temperature=0.6, # Uncomment to adjust temperature. Higher = more creative, lower = more focused
            extra_body={"chat_template_kwargs": {"reasoning_effort": "medium"}}, # Remove this line for Ministral, which doesn't support it
            stream=True # Sends tokens as soon as the model generates them
        )

        reasoning_text = "" # stores the streamed reasoning, if the server returns it separately
        response_text = "" # stores the streamed text from the LLM

        # Handle the stream and show the text
        for chunk in response:
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning", None)
            if reasoning:
                if not reasoning_text:
                    print("\033[90mReasoning:\033[0m ", end="")
                print(f"\033[90m{reasoning}\033[0m", end="", flush=True) # \033[90m = grey, \033[0m = back to normal
                reasoning_text += reasoning
            if delta.content:
                if not response_text:
                    print("\n\nLLM Response: " if reasoning_text else "LLM Response: ", end="")
                print(delta.content, end="", flush=True)
                response_text += delta.content

        # Add the LLM's response to the memory
        messages.append({"role": "assistant", "content": response_text})
        print()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInference cancelled by user.")
        sys.exit(0)
