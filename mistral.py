'''
    ******************************************************************************************
      Assembly:                minions
      Filename:                mistral.py
      Author:                  Terry D. Eppler
      Created:                 09-05-2026

      Last Modified By:        Terry D. Eppler
      Last Modified On:        09-06-2026
    ******************************************************************************************
    <copyright file="mistral.py" company="Terry D. Eppler">

         mistral.py
         Copyright © 2026 Terry D. Eppler

     Permission is hereby granted, free of charge, to any person obtaining a copy
     of this software and associated documentation files (the “Software”),
     to deal in the Software without restriction,
     including without limitation the rights to use, copy, modify, merge, publish,
     distribute, sublicense, and/or sell copies of the Software,
     and to permit persons to whom the Software is furnished to do so,
     subject to the following conditions:

     The above copyright notice and this permission notice shall be included in all
     copies or substantial portions of the Software.

     THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
     INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
     PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
     HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
     CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
     OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

     You can contact me at: terryeppler@gmail.com or eppler.terry@epa.gov

    </copyright>
    <summary>
        Mistral AI Minion implementations.
    </summary>
    ******************************************************************************************
'''
from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator, Sequence
from inspect import isawaitable, iscoroutinefunction
from typing import TypedDict, cast
import asyncio
import json
import os

from mistralai.client import Mistral
from mistralai.client.models import (
    Agent,
    AssistantMessage,
    ChatCompletionResponse,
    CompletionChunk,
    CompletionEvent,
    CodeInterpreterTool,
    CreateAgentRequestTool,
    CreateAgentRequestToolTypedDict,
    DocumentLibraryTool,
    ImageGenerationTool,
    ToolCall,
    ToolMessage,
    UserMessage,
    WebSearchTool,
)
from mistralai.extra.observability.streaming import accumulate_chunks_to_response_dict

from . import throw_if


MistralTool = CreateAgentRequestTool | CreateAgentRequestToolTypedDict
ToolFunction = Callable[ ..., object | Awaitable[ object ] ]
MistralMessage = UserMessage | AssistantMessage | ToolMessage

def throw_if( name: str, value: object ) -> None:
	"""Validate a required fetcher argument.

	Purpose:
	    Validates that a required fetcher argument is present and non-empty before provider,
	    filesystem, or parsing work begins.

	Args:
	    name (str): Argument name included in the validation error message.
	    value (object): Required value checked for ``None``, blank text, or an empty container. Numeric zero and False are valid.

	Returns:
	    None: Validation succeeds silently; invalid values raise ``ValueError``.

	Raises:
	    ValueError: Raised when the method cannot satisfy its documented value requirement.
	"""
	if value is None:
		raise ValueError( f'Argument "{name}" cannot be empty!' )
	if isinstance( value, str ) and (not value.strip( )):
		raise ValueError( f'Argument "{name}" cannot be empty!' )
	if isinstance( value, (list, tuple, dict, set) ) and len( value ) == 0:
		raise ValueError( f'Argument "{name}" cannot be empty!' )
	
class AggregatedChoice( TypedDict ):
    '''Relevant choice data returned by the Mistral stream accumulator.'''

    message: dict[ str, object ]


class AggregatedResponse( TypedDict ):
    '''Relevant response data returned by the Mistral stream accumulator.'''

    choices: list[ AggregatedChoice ]


class Minion:
    """Mistral workflow agent with complete local tool execution."""

    minion_name: str = 'Mistral Minion'

    def __init__( self, model: str, instructions: str,
            tools: Sequence[ MistralTool ] | None=None,
            functions: Sequence[ ToolFunction ] | None=None, max_turns: int=10,
            api_key: str | None=None, name: str | None=None ) -> None:
        """Initialize a Mistral Minion and its remote agent resource.

        Args:
            model (str): Mistral model identifier.
            instructions (str): System instructions for the agent.
            tools (Sequence[MistralTool] | None): Optional Mistral tool schemas.
            functions (Sequence[ToolFunction] | None): Optional matching local callables.
            max_turns (int): Maximum model turns per execution.
            api_key (str | None): Optional Mistral API key override.
            name (str | None): Optional name overriding the implementation default.

        Returns:
            None: Configuration, client, and remote agent are stored.
        """
        throw_if( 'model', model )
        throw_if( 'instructions', instructions )
        if max_turns < 1:
            raise ValueError( 'Argument "max_turns" must be at least 1!' )
        self.name = name or self.minion_name
        throw_if( 'name', self.name )
        self.model = model
        self.instructions = instructions
        self.tools = list( tools or [ ] )
        function_list = list( functions or [ ] )
        self.functions = { function.__name__: function for function in function_list }
        if len( self.functions ) != len( function_list ):
            raise ValueError( 'Argument "functions" must contain unique names!' )
        self.validate_tools( )
        self.max_turns = max_turns
        self.api_key = api_key or os.getenv( 'MISTRAL_API_KEY' )
        throw_if( 'api_key', self.api_key )
        self.client = Mistral( api_key=self.api_key )
        self.provider = self.create( )
        self.result: ChatCompletionResponse | AssistantMessage | None = None


    def get_tool_name( self, tool: MistralTool ) -> str | None:
        """Read a local Mistral function-tool name when present.

        Args:
            tool (MistralTool): Native model or typed dictionary schema.

        Returns:
            str | None: Declared function name, or None for provider-hosted tools.
        """
        if isinstance( tool, dict ):
            if tool.get( 'type' ) != 'function':
                return None
            function = tool.get( 'function' )
            if not isinstance( function, dict ):
                raise TypeError( 'Mistral function tool requires a function object!' )
            name = function.get( 'name' )
        else:
            function = getattr( tool, 'function', None )
            if function is None:
                return None
            name = function.name
        throw_if( 'tool.function.name', name )
        return str( name )


    def validate_tools( self ) -> None:
        """Validate exact schema-to-callable pairing when tools are supplied.

        Returns:
            None: Valid pairs are retained on the Minion.
        """
        names = [ name for tool in self.tools
            if ( name := self.get_tool_name( tool ) ) is not None ]
        if len( names ) != len( set( names ) ):
            raise ValueError( 'Argument "tools" must contain unique function names!' )
        missing = sorted( set( names ).difference( self.functions ) )
        extra = sorted( set( self.functions ).difference( names ) )
        if missing or extra:
            raise ValueError(
                f'Mistral tools and functions must match exactly; missing={missing}, extra={extra}!'
            )


    def create( self ) -> Agent:
        """Create the provider-native remote Mistral agent.

        Returns:
            Agent: Mistral agent resource used for executions.
        """
        return self.client.beta.agents.create(
            name=self.name,
            model=self.model,
            instructions=self.instructions,
            tools=self.tools or None,
        )


    def run( self, prompt: str ) -> ChatCompletionResponse:
        """Execute the complete Mistral workflow synchronously.

        Args:
            prompt (str): User input for the workflow.

        Returns:
            ChatCompletionResponse: Final provider-native completion.
        """
        throw_if( 'prompt', prompt )
        messages: list[ MistralMessage ] = [ UserMessage( content=prompt ) ]
        for _ in range( self.max_turns ):
            result = self.client.agents.complete(
                agent_id=self.provider.id, messages=messages
            )
            self.result = result
            message = result.choices[ 0 ].message
            tool_calls = message.tool_calls or [ ]
            if not tool_calls:
                return result
            messages.append( message )
            messages.extend( self.execute_tools( tool_calls ) )
        raise RuntimeError( f'Mistral workflow exceeded {self.max_turns} model turns!' )


    async def run_async( self, prompt: str ) -> ChatCompletionResponse:
        """Execute the complete Mistral workflow asynchronously.

        Args:
            prompt (str): User input for the workflow.

        Returns:
            ChatCompletionResponse: Final provider-native completion.
        """
        throw_if( 'prompt', prompt )
        messages: list[ MistralMessage ] = [ UserMessage( content=prompt ) ]
        for _ in range( self.max_turns ):
            result = await self.client.agents.complete_async(
                agent_id=self.provider.id, messages=messages
            )
            self.result = result
            message = result.choices[ 0 ].message
            tool_calls = message.tool_calls or [ ]
            if not tool_calls:
                return result
            messages.append( message )
            messages.extend( await self.execute_tools_async( tool_calls ) )
        raise RuntimeError( f'Mistral workflow exceeded {self.max_turns} model turns!' )


    def stream( self, prompt: str ) -> Iterator[ CompletionEvent ]:
        """Start a streamed workflow that continues across local tool calls.

        Args:
            prompt (str): User input for the workflow.

        Returns:
            Iterator[CompletionEvent]: Provider events from every model turn.
        """
        throw_if( 'prompt', prompt )
        return self.stream_events( prompt )


    def stream_events( self, prompt: str ) -> Iterator[ CompletionEvent ]:
        """Execute and stream the complete Mistral tool loop.

        Args:
            prompt (str): Validated user input.

        Yields:
            CompletionEvent: Native event from the active Mistral stream.
        """
        messages: list[ MistralMessage ] = [ UserMessage( content=prompt ) ]
        for _ in range( self.max_turns ):
            chunks: list[ CompletionChunk ] = [ ]
            for event in self.client.agents.stream(
                    agent_id=self.provider.id, messages=messages ):
                chunks.append( event.data )
                yield event
            if not chunks:
                raise RuntimeError( 'Mistral streaming returned no completion chunks!' )
            aggregate = cast(
                AggregatedResponse, accumulate_chunks_to_response_dict( chunks )
            )
            message = AssistantMessage.model_validate(
                aggregate[ 'choices' ][ 0 ][ 'message' ]
            )
            self.result = message
            tool_calls = message.tool_calls or [ ]
            if not tool_calls:
                return
            messages.append( message )
            messages.extend( self.execute_tools( tool_calls ) )
        raise RuntimeError( f'Mistral workflow exceeded {self.max_turns} model turns!' )


    def execute_tools( self, tool_calls: Sequence[ ToolCall ] ) -> list[ ToolMessage ]:
        """Execute synchronous Mistral tool calls.

        Args:
            tool_calls (Sequence[ToolCall]): Provider-requested function calls.

        Returns:
            list[ToolMessage]: Correlated tool-result messages.
        """
        messages: list[ ToolMessage ] = [ ]
        for tool_call in tool_calls:
            function = self.functions.get( tool_call.function.name )
            if function is None:
                raise ValueError(
                    f'Mistral requested an unregistered tool: "{tool_call.function.name}"!'
                )
            arguments = self.parse_arguments( tool_call.function.arguments )
            output = function( **arguments )
            if isawaitable( output ):
                raise TypeError( f'Tool "{tool_call.function.name}" requires async execution!' )
            messages.append( ToolMessage(
                name=tool_call.function.name,
                content=self.serialize_result( output ),
                tool_call_id=tool_call.id,
            ) )
        return messages


    async def execute_tools_async( self,
            tool_calls: Sequence[ ToolCall ] ) -> list[ ToolMessage ]:
        """Execute asynchronous Mistral tool calls.

        Args:
            tool_calls (Sequence[ToolCall]): Provider-requested function calls.

        Returns:
            list[ToolMessage]: Correlated tool-result messages.
        """
        messages: list[ ToolMessage ] = [ ]
        for tool_call in tool_calls:
            function = self.functions.get( tool_call.function.name )
            if function is None:
                raise ValueError(
                    f'Mistral requested an unregistered tool: "{tool_call.function.name}"!'
                )
            arguments = self.parse_arguments( tool_call.function.arguments )
            if iscoroutinefunction( function ):
                output = await function( **arguments )
            else:
                output = await asyncio.to_thread( function, **arguments )
                if isawaitable( output ):
                    output = await output
            messages.append( ToolMessage(
                name=tool_call.function.name,
                content=self.serialize_result( output ),
                tool_call_id=tool_call.id,
            ) )
        return messages


    @staticmethod
    def parse_arguments( arguments: str | dict[ str, object ] ) -> dict[ str, object ]:
        """Parse and validate model-supplied tool arguments.

        Args:
            arguments (str | dict[str, object]): JSON or decoded keyword arguments.

        Returns:
            dict[str, object]: Validated keyword arguments.
        """
        values = json.loads( arguments ) if isinstance( arguments, str ) else arguments
        if not isinstance( values, dict ):
            raise TypeError( 'Tool arguments must be a JSON object!' )
        return values


    @staticmethod
    def serialize_result( result: object ) -> str:
        """Serialize a local tool result.

        Args:
            result (object): Value returned by a tool.

        Returns:
            str: Provider-compatible result content.
        """
        return result if isinstance( result, str ) else json.dumps( result, default=str )


class DataMinion( Minion ):
    """Mistral Minion specialized for data workflows."""

    minion_name: str = 'Data Minion'


class GovernanceMinion( Minion ):
    """Mistral Minion specialized for governance workflows."""

    minion_name: str = 'Governance Minion'


class ResearchMinion( Minion ):
    """Mistral Minion specialized for research workflows."""

    minion_name: str = 'Research Minion'

class CodingMinion( Minion ):
    """Mistral Minion specialized for software workflows."""

    minion_name: str = 'Coding Minion'


class WritingMinion( Minion ):
    """Mistral Minion specialized for writing workflows."""

    minion_name: str = 'Writing Minion'


class PlanningMinion( Minion ):
    """Mistral Minion specialized for planning workflows."""

    minion_name: str = 'Planning Minion'


class ComplianceMinion( Minion ):
    """Mistral Minion specialized for compliance, legal, and budget workflows."""

    minion_name: str = 'Compliance Minion'


class BusinessMinion( Minion ):
    """Mistral Minion specialized for business, finance, and marketing workflows."""

    minion_name: str = 'Business Minion'


class ImageGenerationMinion( Minion ):
    """Mistral Minion specialized for image-generation workflows."""

    minion_name: str = 'Image Generation Minion'


class ImageAnalysisMinion( Minion ):
    """Mistral Minion specialized for image-analysis workflows."""

    minion_name: str = 'Image Analysis Minion'


class ImageEditingMinion( Minion ):
    """Mistral Minion specialized for image-editing workflows."""

    minion_name: str = 'Image Editing Minion'


class TranslationMinion( Minion ):
    """Mistral Minion specialized for translation workflows."""

    minion_name: str = 'Translation Minion'


class TranscriptionMinion( Minion ):
    """Mistral Minion specialized for transcription workflows."""

    minion_name: str = 'Transcription Minion'


class SpeechMinion( Minion ):
    """Mistral Minion specialized for speech workflows."""

    minion_name: str = 'Speech Minion'

__all__: list[ str ] = [ 'BusinessMinion', 'CodeInterpreterTool', 'CodingMinion',
        'ComplianceMinion', 'DataMinion', 'DocumentLibraryTool', 'GovernanceMinion',
        'ImageAnalysisMinion', 'ImageEditingMinion', 'ImageGenerationMinion',
        'ImageGenerationTool', 'Minion', 'MistralTool', 'PlanningMinion', 'ResearchMinion',
        'SpeechMinion', 'ToolFunction', 'TranscriptionMinion', 'TranslationMinion',
        'WebSearchTool', 'WritingMinion', ]
