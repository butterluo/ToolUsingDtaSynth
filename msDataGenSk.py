import os, sys
sys.path.insert(0, "/home/azureuser/cloudfiles/code/SRC/Agent/ms-func-call-data-synthes/")

from argparse import ArgumentParser, Namespace
from pathlib import Path

from datasynth.generate_synthetic_pairs2 import generate_synthetic_data
from datasynth.verify_generated_query_answer_pairs2 import verify_generated_data
from datasynth.apply_chat_message_format import apply_chat_message_format

from dotenv import load_dotenv
load_dotenv()

import asyncio
from enum import Enum
from typing import ClassVar, Any, Dict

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

class DataGenKey:
    CfgPath = "config-path"
    QAJsnPath = "qa-jsonl-path"
    FuncDefPath = "function-definitions-path"
    GenOutPath = "gen-output-path"
    VrfQAPath = "verified-query-answer-path"
    FrmtSftPath = "formated-sft-path"

class CommnEvents(Enum):
    StartProcess = "startProcess"
    Exit = "exit"

class IntroStep(KernelProcessStep):
    @kernel_function
    async def print_intro_message(self, context: KernelProcessStepContext):
        print("Welcome to Processes in Semantic Kernel.\n")

class EndStep(KernelProcessStep):
    @kernel_function
    async def print_final_message(self, context: KernelProcessStepContext):
        print("See you next time.\n")
        await context.emit_event(process_event=CommnEvents.Exit, data=None)
        return

class GenDataFromSeedStep(KernelProcessStep):
    EventStart:ClassVar ="GenDataFromSeedStepStart"
    EventEnd:ClassVar  ="GenDataFromSeedStepEnd"

    @kernel_function(name="genDataFromSeed")
    async def genDataFromSeed(self, context: KernelProcessStepContext, gdCtx:Any):
        config_path = gdCtx[PrcCtx.Ctx][DataGenKey.CfgPath]
        qa_jsonl_path = gdCtx[PrcCtx.Ctx][DataGenKey.QAJsnPath]
        function_definitions_path = gdCtx[PrcCtx.Ctx][DataGenKey.FuncDefPath]
        output_path = gdCtx[PrcCtx.Ctx][DataGenKey.GenOutPath]
        generate_synthetic_data(
            config_path=config_path,
            qa_jsonl_path=qa_jsonl_path,
            function_definitions_path=function_definitions_path,
            output_path=output_path,
        )
        await context.emit_event(process_event=GenDataFromSeedStep.EventEnd, data=gdCtx)


class VerifyDataStep(KernelProcessStep):
    EventStart:ClassVar ="VerifyDataStepStart"
    EventEnd:ClassVar  ="VerifyDataStepEnd"
    
    @kernel_function(name="verifyData")
    async def verifyData(self, context: KernelProcessStepContext, gdCtx:Any):
        verified_query_answer_path = gdCtx[PrcCtx.Ctx][DataGenKey.VrfQAPath]
        function_definitions_path = gdCtx[PrcCtx.Ctx][DataGenKey.FuncDefPath]
        generated_query_answer_path = gdCtx[PrcCtx.Ctx][DataGenKey.GenOutPath]
        verify_generated_data(
            function_definitions_path=function_definitions_path,
            generated_query_answer_path=generated_query_answer_path,
            verified_query_answer_path=verified_query_answer_path,
        )
        await context.emit_event(process_event=VerifyDataStep.EventEnd, data=gdCtx)


class FormatDataStep(KernelProcessStep):
    EventStart:ClassVar ="FormatDataStepStart"
    EventEnd:ClassVar  ="FormatDataStepEnd"
    
    @kernel_function(name="verifyData")
    async def verifyData(self, context: KernelProcessStepContext, gdCtx:Any):
        input_path = gdCtx[PrcCtx.Ctx][DataGenKey.VrfQAPath]
        output_path = gdCtx[PrcCtx.Ctx][DataGenKey.FrmtSftPath]
        apply_chat_message_format(input_path=input_path, output_path=output_path)
        await context.emit_event(process_event=FormatDataStep.EventEnd, data=gdCtx)

kernel = Kernel()

async def datasynth_processes(
        config_path,
        qa_jsonl_path,
        function_definitions_path,
        gen_output_path,
        verified_query_answer_path,
        formated_sft_path):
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

    process = ProcessBuilder(name="DataSynth")

    introStep = process.add_step(IntroStep)
    endStep = process.add_step(EndStep)
    genDataFromSeedStep = process.add_step(GenDataFromSeedStep)
    verifyDataStep = process.add_step(VerifyDataStep)
    formatDataStep = process.add_step(FormatDataStep)

    process.on_input_event(event_id=CommnEvents.StartProcess).send_event_to(genDataFromSeedStep)
    genDataFromSeedStep.on_event(event_id=GenDataFromSeedStep.EventEnd).send_event_to(verifyDataStep)
    verifyDataStep.on_event(event_id=VerifyDataStep.EventEnd).send_event_to(formatDataStep)
    formatDataStep.on_event(event_id=FormatDataStep.EventEnd).send_event_to(endStep)
    endStep.on_event(event_id=CommnEvents.Exit).stop_process()

    # Build the kernel process
    kernel_process = process.build()

    gdCtx = {
        PrcCtx.Ctx: {
            DataGenKey.CfgPath: config_path,
            DataGenKey.QAJsnPath: qa_jsonl_path,
            DataGenKey.FuncDefPath: function_definitions_path,
            DataGenKey.GenOutPath: gen_output_path,
            DataGenKey.VrfQAPath: verified_query_answer_path,
            DataGenKey.FrmtSftPath: formated_sft_path,
        },
        PrcCtx.PrevStp: {}
    }

    # Start the process
    await start(
        process=kernel_process,
        kernel=kernel,
        initial_event=KernelProcessEvent(id=CommnEvents.StartProcess, data=gdCtx),
    )

def parse_arguments() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "--config-path",
        type=Path,
        default="/home/azureuser/cloudfiles/code/SRC/Agent/ms-func-call-data-synthes/prompts/generator_config.yaml",
        help="The path to the configuration yaml file to use for generating the synthetic data.",
    )
    parser.add_argument(
        "--qa-jsonl-path",
        type=Path,
        default="/home/azureuser/cloudfiles/code/SRC/Agent/ms-func-call-data-synthes/data/examples/seed_qa_dataset.jsonl",
        help="The path to QA pair jsonl file to use for generating the synthetic data.",
    )
    parser.add_argument(
        "--function-definitions-path",
        type=Path,
        default="/home/azureuser/cloudfiles/code/SRC/Agent/ms-func-call-data-synthes/data/examples/functions_definition.json",
        help="The path to function definitions json file.",
    )
    parser.add_argument(
        "--gen-output-path",
        type=Path,
        default="/home/azureuser/cloudfiles/code/SRC/Agent/ms-func-call-data-synthes/data/examples/BtTstAtst_SK1.jsonl",
        help="The output file to save the synthetic data to.",
    )
    parser.add_argument(
        "--verified-query-answer-path",
        type=Path,
        default="/home/azureuser/cloudfiles/code/SRC/Agent/ms-func-call-data-synthes/data/examples/BtTstAtst_vfyd_SK1.jsonl",
        help="Path to the output file for verified data.",
    )
    parser.add_argument(
        "--formated-sft-path",
        type=Path,
        default="/home/azureuser/cloudfiles/code/SRC/Agent/ms-func-call-data-synthes/data/examples/BtTstAtst_sft_SK1.jsonl",
        help="The output file to save the fine-tuning format data to.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_arguments()
    asyncio.run(datasynth_processes(
        config_path=args.config_path,
        qa_jsonl_path=args.qa_jsonl_path,
        function_definitions_path=args.function_definitions_path,
        gen_output_path=args.gen_output_path,
        verified_query_answer_path=args.verified_query_answer_path,
        formated_sft_path=args.formated_sft_path,
    ), debug=True)