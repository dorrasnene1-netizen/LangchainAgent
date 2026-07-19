import requests
import gradio as gr


API_URL = "http://127.0.0.1:8000/invoke"


def chat_with_agent(message, history):
    if not message or not message.strip():
        return history, "Please enter a question."

    try:
        payload = {
            "input": message
        }

        response = requests.post(
            API_URL,
            json=payload,
            timeout=90
        )

        response.raise_for_status()
        data = response.json()

        answer = data.get("output", "No response from agent.")

        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": answer
        })

        return history, "Response generated successfully."

    except requests.exceptions.ConnectionError:
        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": "Backend server is not running. Please start it with: python server.py"
        })

        return history, "Backend connection error."

    except requests.exceptions.Timeout:
        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": "The request took too long. Please try again."
        })

        return history, "Request timeout."

    except Exception as error:
        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": f"Error: {str(error)}"
        })

        return history, "Unexpected error."


def clear_chat():
    return [], "Chat cleared."


with gr.Blocks(
    title="LangChain Agent Assistant"
) as demo:

    gr.Markdown(
        """
        # 🤖 LangChain Agent Assistant

        Ask a question and the agent will decide whether to answer directly, use web search, or use the math tool.

        **Backend:** FastAPI  
        **Agent:** LangChain + Groq  
        **Tools:** SerpAPI Search + Math Tool  
        **Frontend:** Gradio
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

                The agent can use:

                - 🔎 **Web Search**  
                  For recent or factual questions.

                - 🧮 **Math Tool**  
                  For calculations.

                - 💬 **LLM Reasoning**  
                  For explanations and general questions.
                """
            )

            gr.Markdown(
                """
                ## ✅ Example Questions

                Click one example below and press Send.
                """
            )

            gr.Examples(
                examples=[
                    "What is 25 * 18?",
                    "What is the square root of 144 plus 50?",
                    "Who is the current CEO of Nvidia?",
                    "Search for recent AI news.",
                    "Explain LangChain simply.",
                    "What is the difference between LangChain and LangGraph?"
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
        server_port=7860,
        theme=gr.themes.Soft()
    )