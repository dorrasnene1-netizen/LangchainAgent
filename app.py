import requests
import gradio as gr


API_URL = "http://127.0.0.1:8000/agent/invoke"


def chat_with_agent(message, history):
    if not message or not message.strip():
        return history, "Please enter a question."

    try:
        payload = {
            "input": {
                "input": message
            }
        }

        response = requests.post(
            API_URL,
            json=payload,
            timeout=90
        )

        response.raise_for_status()
        data = response.json()

        output = data.get("output", "")

        if isinstance(output, dict):
            answer = output.get("output", "No response from agent.")
        else:
            answer = str(output)

        history.append((message, answer))

        return history, "Response generated successfully."

    except requests.exceptions.ConnectionError:
        history.append((
            message,
            "Backend server is not running. Please start it with: python server.py"
        ))
        return history, "Backend connection error."

    except requests.exceptions.Timeout:
        history.append((
            message,
            "The request took too long. Please try again."
        ))
        return history, "Request timeout."

    except Exception as error:
        history.append((
            message,
            f"Error: {str(error)}"
        ))
        return history, "Unexpected error."


def clear_chat():
    return [], "Chat cleared."


with gr.Blocks(
    title="LangChain Agent with LangServe"
) as demo:

    gr.Markdown(
        """
        # 🤖 LangChain Agent with LangServe

        This frontend communicates with a **LangChain Agent** served through **LangServe**.

        The agent can decide by itself whether to:
        - answer directly with the LLM
        - use the Web Search tool
        - use the Calculator tool
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Conversation",
                height=480
            )

            with gr.Row():
                user_input = gr.Textbox(
                    label="Your question",
                    placeholder="Ask me anything...",
                    lines=2,
                    scale=8
                )

                send_button = gr.Button(
                    "Send",
                    variant="primary",
                    scale=1
                )

            with gr.Row():
                clear_button = gr.Button("Clear chat")
                status = gr.Textbox(
                    label="Status",
                    value="Ready.",
                    interactive=False
                )

        with gr.Column(scale=1):
            gr.Markdown(
                """
                ## 🧰 Agent Tools

                - 🔎 **Web Search**  
                  Used for recent or factual online information.

                - 🧮 **Calculator**  
                  Used for mathematical operations.

                - 💬 **LLM Reasoning**  
                  Used for explanations and general questions.
                """
            )

            gr.Markdown(
                """
                ## ✅ Examples
                """
            )

            gr.Examples(
                examples=[
                    "What is 25 * 18?",
                    "What is the square root of 144 plus 50?",
                    "Who is the current CEO of Nvidia?",
                    "Search for recent AI news.",
                    "Explain LangChain simply.",
                    "What is the difference between LangChain and LangServe?"
                ],
                inputs=user_input
            )

    send_button.click(
        fn=chat_with_agent,
        inputs=[user_input, chatbot],
        outputs=[chatbot, status]
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=user_input
    )

    user_input.submit(
        fn=chat_with_agent,
        inputs=[user_input, chatbot],
        outputs=[chatbot, status]
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=user_input
    )

    clear_button.click(
        fn=clear_chat,
        inputs=None,
        outputs=[chatbot, status]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860
    )