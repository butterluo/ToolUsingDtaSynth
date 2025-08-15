# Copyright (c) Microsoft. All rights reserved.
import os, sys
from dotenv import load_dotenv
load_dotenv()

import asyncio
from enum import Enum
from typing import ClassVar, Any

from pydantic import Field

from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.chat_completion_client_base import ChatCompletionClientBase
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, AzureChatCompletion
from semantic_kernel.contents import ChatHistory
from semantic_kernel.functions import kernel_function
from semantic_kernel.kernel_pydantic import KernelBaseModel
from semantic_kernel.processes.kernel_process.kernel_process_step import KernelProcessStep
from semantic_kernel.processes.kernel_process.kernel_process_step_context import KernelProcessStepContext
from semantic_kernel.processes.kernel_process.kernel_process_step_state import KernelProcessStepState
from semantic_kernel.processes.local_runtime.local_event import KernelProcessEvent
from semantic_kernel.processes.local_runtime.local_kernel_process import start
from semantic_kernel.processes.process_builder import ProcessBuilder

class PrcCtx(Enum):
    Ctx = "PrcCtx"
    PrevStp = "PrevStp"

class CommonEvents(Enum):
    UserInputReceived = "UserInputReceived"
    AssistantResponseGenerated = "AssistantResponseGenerated"


class ChatBotEvents(Enum):
    StartProcess = "startProcess"
    IntroComplete = "introComplete"
    AssistantResponseGenerated = "assistantResponseGenerated"
    Exit = "exit"


class UserInputState(KernelBaseModel):
    user_inputs: list[str] = []
    current_input_index: int = 0


class UserInputStep(KernelProcessStep[UserInputState]):
    GET_USER_INPUT: ClassVar[str] = "get_user_input"

    def create_default_state(self) -> "UserInputState":
        """Creates the default UserInputState."""
        return UserInputState()

    def populate_user_inputs(self):
        """Method to be overridden by the user to populate with custom user messages."""
        pass

    async def activate(self, state: KernelProcessStepState[UserInputState]):
        """Activates the step and sets the state.""" #@# 重新父类KernelProcessStep的方法.该step实例初始化时会调用
        print("-----------UserInputStep.activate-----------")
        state.state = state.state or self.create_default_state()
        self.state = state.state
        self.populate_user_inputs()

    @kernel_function(name=GET_USER_INPUT)
    async def get_user_input(self, context: KernelProcessStepContext, answer: Any):
        """Gets the user input."""
        print(f">>>tmparam>>>{answer}")
        if not self.state:
            raise ValueError("State has not been initialized")

        user_message = input("USER: ")

        # print(f"USER: {user_message}")

        if "exit" in user_message:
            await context.emit_event(process_event=ChatBotEvents.Exit, data=None)
            return

        self.state.current_input_index += 1
        dataDic = {
            PrcCtx.Ctx:{
                "keyA":1,
                "keyB":2
            },
            PrcCtx.PrevStp:{
                "usrInp":user_message
            }
        }
        # Emit the user input event
        await context.emit_event(process_event=CommonEvents.UserInputReceived, data=dataDic)


class ScriptedInputStep(UserInputStep):
    def populate_user_inputs(self):
        """Override the method to populate user inputs for the chat step."""
        if self.state is not None:
            self.state.user_inputs.append("Hello")
            self.state.user_inputs.append("How tall is the tallest mountain?")
            self.state.user_inputs.append("How low is the lowest valley?")
            self.state.user_inputs.append("How wide is the widest river?")
            self.state.user_inputs.append("exit")

    @kernel_function
    async def get_user_input(self, context: KernelProcessStepContext):
        """Gets the user input."""
        if not self.state:
            raise ValueError("State has not been initialized")

        user_message = self.state.user_inputs[self.state.current_input_index]

        print(f"USER: {user_message}")

        if "exit" in user_message:
            await context.emit_event(process_event=ChatBotEvents.Exit, data=None)
            return

        self.state.current_input_index += 1

        # Emit the user input event
        await context.emit_event(process_event=CommonEvents.UserInputReceived, data=user_message)

class IntroStep(KernelProcessStep):
    @kernel_function
    async def print_intro_message(self):
        print("Welcome to Processes in Semantic Kernel.\n")

class ChatBotState(KernelBaseModel):
    """The state object for ChatBotResponseStep."""

    chat_messages: list = []
    chat_history: ChatHistory = None

SERVICE_ID = "default"

class ChatBotResponseStep(KernelProcessStep[ChatBotState]):
    GET_CHAT_RESPONSE: ClassVar[str] = "get_chat_response"

    state: ChatBotState = Field(default_factory=ChatBotState)

    async def activate(self, state: "KernelProcessStepState[ChatBotState]"):
        """Activates the step and initializes the state object."""
        self.state = state.state or ChatBotState()
        self.state.chat_messages = self.state.chat_messages or []
        self.state.chat_history = ChatHistory()

    @kernel_function(name=GET_CHAT_RESPONSE)
    async def get_chat_response(self, context: KernelProcessStepContext, user_message, kernel: "Kernel"):
        """Generates a response from the chat completion service."""
        inpDic = user_message
        user_message = inpDic[PrcCtx.PrevStp]["usrInp"]
        inpDic[PrcCtx.Ctx]["keyA"] = inpDic[PrcCtx.Ctx]["keyA"] + 2
        print(f" inpDic:{inpDic}")
        # Add user message to the state
        self.state.chat_messages.append({"role": "user", "message": user_message})

        # Get chat completion service and generate a response
        chat_service: ChatCompletionClientBase = kernel.get_service(service_id=SERVICE_ID)
        settings = chat_service.instantiate_prompt_execution_settings(service_id=SERVICE_ID)

        # chat_history = ChatHistory()
        # chat_history.add_user_message(user_message)
        self.state.chat_history.add_user_message(user_message)
        print(f"chat_history**:{self.state.chat_history}")
        print(f"chat_messages**:{self.state.chat_messages}")

        response = await chat_service.get_chat_message_contents(chat_history=self.state.chat_history, settings=settings)

        if response is None:
            raise ValueError("Failed to get a response from the chat completion service.")

        answer = response[0].content

        print(f"ASSISTANT: {answer}")
        self.state.chat_history.add_assistant_message(answer)
        # Update state with the response
        self.state.chat_messages.append(answer)

        # Emit an event: assistantResponse
        await context.emit_event(process_event=ChatBotEvents.AssistantResponseGenerated, data=answer)


kernel = Kernel()


async def step01_processes(scripted: bool = True):
    endpoint = os.getenv("MDL_URL_1", "")
    deployment = os.getenv("MDL_1", "")
    subscription_key = os.getenv("MDL_KEY_1", "")
    api_version = os.getenv("MDL_APIV_1", "")
    kernel.add_service(AzureChatCompletion(
        service_id="default",
        api_key=subscription_key,
        deployment_name=deployment,
        endpoint=endpoint,
        api_version=api_version,
        ))

    process = ProcessBuilder(name="ChatBot")

    # Define the steps on the process builder based on their types, not concrete objects
    # intro_step = process.add_step(IntroStep)
    user_input_step = process.add_step(ScriptedInputStep if scripted else UserInputStep)
    response_step = process.add_step(ChatBotResponseStep)

    # Define the input event that starts the process and where to send it
    # process.on_input_event(event_id=ChatBotEvents.StartProcess).send_event_to(target=intro_step)

    # Define the event that triggers the next step in the process
    # intro_step.on_function_result(function_name=IntroStep.print_intro_message.__name__).send_event_to(
    #     target=user_input_step
    # )

    process.on_input_event(event_id=ChatBotEvents.StartProcess).send_event_to(user_input_step, parameter_name="answer", answer="")

    # Define the event that triggers the process to stop
    user_input_step.on_event(event_id=ChatBotEvents.Exit).stop_process()
    # For the user step, send the user input to the response step
    user_input_step.on_event(event_id=CommonEvents.UserInputReceived).send_event_to(
        target=response_step, parameter_name="user_message"
    )

    # For the response step, send the response back to the user input step
    response_step.on_event(event_id=ChatBotEvents.AssistantResponseGenerated).send_event_to(user_input_step)

    # Build the kernel process
    kernel_process = process.build()

    # Start the process
    await start(
        process=kernel_process,
        kernel=kernel,
        initial_event=KernelProcessEvent(id=ChatBotEvents.StartProcess, data={}),#@#由于第一个执行的step(由StartProcess触发的)的函数get_user_input中需要输入参数,因此这里的data即使没有输入也要给个{},否则None的话会报错
    )


if __name__ == "__main__":
    # if you want to run this sample with your won input, set the below parameter to False
    asyncio.run(step01_processes(scripted=False), debug=True)
