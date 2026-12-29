# Different Framework for UI

Before 2025, it makes senses to use python based UI to develop demonstation around data engineering and machine learning. The improvement to code creation with LLM, is showing creating vuejs, reactjs, html and css is mostly trivial.

Here are still a list of frameworks to consider

## Gradio

Gradio is the fastest way to demo stuff with a user interface. One of its advantages against StreamLit is the capacity to share data between pages and elements.

[Quickstart](https://www.gradio.app/guides/quickstart)

```sh
# For continuous development
gradio main.py
# For running a server
python main.app
```

Open in a browser on http://localhost:7860

[My first app](https://github.com/jbcodeforce/ML-studies/tree/main/techno/gradio/1_basic.py)

### Main concepts

* A python function can be wrapped with a user interface
* Use `gr.Blocks` to develop custom interface. Components are automatically added to the Blocks as they are created within the `with` clause. It is a classic python function. 
* Any Component that acts as an input to an event listener is made interactive
* Global state can be set via variable at the top of the program, and are shared between connected session

* [Chatbot](https://www.gradio.app/docs/gradio/chatbot) and [ChatInterface](https://www.gradio.app/guides/creating-a-chatbot-fast) to build simple user interface for a chat bot demo.

### How to

* Add [accordion to an interface](https://www.gradio.app/guides/the-interface-class#additional-inputs-within-an-accordion)
* To make an output R/W:  `output = gr.Textbox(label="Output", interactive=True)`
* [Updating Component Configurations](https://www.gradio.app/guides/blocks-and-event-listeners#updating-component-configurations)

---


## Nice GUI

[Nice GUI](https://nicegui.io/documentation) is another open-source python library to build UI with better support of states between pages.

It uses pages, components, events, and handlers. Components are arranged on a page using layouts. Layouts provide things like grids, tabs, carousels, expansions, menu.
It can be customized with Tailwind classes and Quasar components to control the style or behavior of the components.

The server is FastAPI. 

### How to

* [Product documentation getting started](https://nicegui.io/documentation)
* [Git repo with samples](https://github.com/zauberzeug/nicegui/tree/main/examples)

---


## [Streamlit](https://streamlit.io/)

Streamlit is an open-source Python library that makes it easy to create and share beautiful, custom web apps for machine learning and data science. It uses an integrated cloud based IDE with integration to github codespaces and deploy on streamlit SaaS servers.

See [Getting started](https://docs.streamlit.io/library/get-started/create-an-app)

### Main concepts

* Use a CLI to start an Streamlit server.

```sh
streamlit run your_script.py
# or 
python -m streamlit run your_script.py
# or using a script in a git url
streamlit run https://raw.githubusercontent.com/streamlit/demo-uber-nyc-pickups/main/streamlit_app.py
```

* Support continuous interactive loop development experience
* Can present Pandas dataframe directly in the page withing a table widget.
* Streamlit makes it easy to organize the widgets in a left panel sidebar with `st.sidebar`. 
* It supports Light and Dark themes out of the box, and custom theme.
* Support multiple pages application.


### Samples

* [Getting Started](https://docs.streamlit.io/library/get-started/create-an-app) with [matching code]() to test it.
* Run the app in Docker, see the Dockerfile [in this project / folder (llm-ref-arch-demo/sa-tools/user-interface)](https://github.com/jbcodeforce/llm-ref-arch-demo/blob/main/sa-tools/user-interface/Dockerfile)
* Some [best practices here](https://pmbaumgartner.github.io/streamlitopedia/front/introduction.html).
* [Streamlit Cheat Sheet app in Streamlit](https://cheat-sheet.streamlit.app/).

### Some How To


???- question "File Uploaded and processing"
    ```python
    pdf = st.file_uploader('Upload your PDF Document', type='pdf')
    if pdf is not None:
        reader = PdfReader(pdf)
    ```
    See [e2e-demos/chat_with_pdf/app.py](https://github.com/jbcodeforce/ML-studies/blob/main/e2e-demos/chat_with_pdf/app.py)

???- question "How to share data between pages?"
    Use st.session_state. For example a page get some settings in a form and a save button. The supporting function needs to use the session_state.

    ```python
        if save_button:
            data={"callWithVectorStore":callWithVectorStore, "callWithDecisionService": callWithDecisionService, "llm_provider": llm_provider }
            st.write(data)
            st.session_state["app_config"]=data
    ```
    In other page use something as:

    ```python
    if 'app_config' not in st.session_state:
    st.session_state['app_config']= {
        "callWithVectorStore":False, 
        "callWithDecisionService": False, 
        "llm_provider": "openAI" 
        }

    app_config=st.session_state['app_config']
    ```
