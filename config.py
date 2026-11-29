'''
    ******************************************************************************************
      Assembly:                minions
      Filename:                config.py
      Author:                  Terry D. Eppler
      Created:                 09-03-2026

      Last Modified By:        Terry D. Eppler
      Last Modified On:        09-06-2026
    ******************************************************************************************
    <copyright file="config.py" company="Terry D. Eppler">

         config.py
         Copyright © 2026 Terry D. Eppler

     Permission is hereby granted, free of charge, to any person obtaining a copy
     of this software and associated documentation files (the “Software”), to deal
     in the Software without restriction, including without limitation the rights
     to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
     of the Software, and to permit persons to whom the Software is furnished to do so,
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
        Environment and model configuration for Minions.
    </summary>
    ******************************************************************************************
'''

import os
from pathlib import Path
from .boogr import Error, Logger, throw_if

# -------------- APP-LEVEL UTILITIES -------------

def get_bool( name: str, default: bool=False ) -> bool:
	"""Read a Boolean environment variable.

	Purpose:
		Parses a recognized Boolean representation. An absent variable returns the supplied
		default; an unrecognized defined value is rejected.

	Args:
		name (str): Nonblank environment variable name.
		default (bool): Default value when the variable is absent; defaults to False.

	Returns:
		bool: Parsed Boolean value or the supplied default.

	Raises:
		Error: If the argument or defined environment value is invalid.
	"""
	try:
		throw_if( 'name', name )
		if not isinstance( name, str ):
			raise TypeError( 'Argument "name" must be a string!' )
		if not isinstance( default, bool ):
			raise TypeError( 'Argument "default" must be a Boolean!' )
		value = os.getenv( name )
		if value is None:
			return default
		value = value.strip( ).lower( )
		if value in ('1', 'true', 'yes', 'y', 'on'):
			return True
		if value in ('0', 'false', 'no', 'n', 'off'):
			return False
		raise ValueError( f'Environment variable "{name}" must contain a Boolean value!' )
	except Exception as e:
		exception = Error( e )
		exception.module = 'config'
		exception.cause = 'get_bool'
		exception.method = 'get_bool( name: str, default: bool=False ) -> bool'
		Logger( ).write( exception )
		raise exception


def get_int( name: str, default: int ) -> int:
	"""Read an integer environment variable.

	Purpose:
		Converts environment text into an integer. An absent or empty variable returns the
		supplied default; malformed nonempty values are rejected.

	Args:
		name (str): Nonblank environment variable name.
		default (int): Integer default, excluding Boolean values.

	Returns:
		int: Parsed integer value or the supplied default.

	Raises:
		Error: If an argument or defined environment value is invalid.
	"""
	try:
		throw_if( 'name', name )
		if not isinstance( name, str ):
			raise TypeError( 'Argument "name" must be a string!' )
		throw_if( 'default', default )
		if not isinstance( default, int ) or isinstance( default, bool ):
			raise TypeError( 'Argument "default" must be an integer!' )
		value = os.getenv( name )
		return default if value in (None, '') else int( value )
	except Exception as e:
		exception = Error( e )
		exception.module = 'config'
		exception.cause = 'get_int'
		exception.method = 'get_int( name: str, default: int ) -> int'
		Logger( ).write( exception )
		raise exception


def get_float( name: str, default: float ) -> float:
	"""Read a floating-point environment variable.

	Purpose:
		Converts environment text into a floating-point number. An absent or empty variable
		returns the supplied default; malformed nonempty values are rejected.

	Args:
		name (str): Nonblank environment variable name.
		default (float): Numeric default; integers are accepted, but Booleans are not.

	Returns:
		float: Parsed floating-point value or the supplied numeric default.

	Raises:
		Error: If an argument or defined environment value is invalid.
	"""
	try:
		throw_if( 'name', name )
		if not isinstance( name, str ):
			raise TypeError( 'Argument "name" must be a string!' )
		throw_if( 'default', default )
		if not isinstance( default, (int, float) ) or isinstance( default, bool ):
			raise TypeError( 'Argument "default" must be numeric!' )
		value = os.getenv( name )
		return default if value in (None, '') else float( value )
	except Exception as e:
		exception = Error( e )
		exception.module = 'config'
		exception.cause = 'get_float'
		exception.method = 'get_float( name: str, default: float ) -> float'
		Logger( ).write( exception )
		raise exception


def get_path( name: str, default: Path ) -> Path:
	"""Read a path environment variable.

	Purpose:
		Resolves the supplied environment path, or the default path when the variable is absent
		or empty. Invalid arguments and path resolution failures are propagated.

	Args:
		name (str): Nonblank environment variable name.
		default (Path): Default filesystem path.

	Returns:
		Path: Resolved environment path or resolved default path.

	Raises:
		Error: If an argument or path resolution is invalid.
	"""
	try:
		throw_if( 'name', name )
		throw_if( 'default', default )
		if not isinstance( name, str ):
			raise TypeError( 'Argument "name" must be a string!' )
		if not isinstance( default, Path ):
			raise TypeError( 'Argument "default" must be a Path!' )
		value = os.getenv( name )
		return Path( value ).resolve( ) if value else default.resolve( )
	except Exception as e:
		exception = Error( e )
		exception.module = 'config'
		exception.cause = 'get_path'
		exception.method = 'get_path( name: str, default: Path ) -> Path'
		Logger( ).write( exception )
		raise exception


def get_text( name: str, default: str ) -> str:
	"""Read a text environment variable.

	Purpose:
		Returns the environment value unchanged. An absent or empty variable returns the
		supplied default, which may itself be an empty string.

	Args:
		name (str): Nonblank environment variable name.
		default (str): Default text; an empty string is valid.

	Returns:
		str: Environment value or supplied default.

	Raises:
		Error: If an argument is invalid.
	"""
	try:
		throw_if( 'name', name )
		if not isinstance( name, str ):
			raise TypeError( 'Argument "name" must be a string!' )
		if not isinstance( default, str ):
			raise TypeError( 'Argument "default" must be a string!' )
		value = os.getenv( name )
		return default if value in (None, '') else value
	except Exception as e:
		exception = Error( e )
		exception.module = 'config'
		exception.cause = 'get_text'
		exception.method = 'get_text( name: str, default: str ) -> str'
		Logger( ).write( exception )
		raise exception

# ------ CONSTANTS  -------------------

BASE_DIR: Path = Path( __file__ ).resolve( ).parent
ROOT_DIR: Path = BASE_DIR

# ------ MODEL PROVIDER CREDENTIALS  -------------------

OPENAI_API_KEY: str = os.getenv( 'OPENAI_API_KEY', '' )
GOOGLE_API_KEY: str = os.getenv( 'GOOGLE_API_KEY', '' )
GEMINI_API_KEY: str = os.getenv( 'GEMINI_API_KEY', '' )
ANTHROPIC_API_KEY: str = os.getenv( 'ANTHROPIC_API_KEY', '' )
CLAUDE_API_KEY: str = ANTHROPIC_API_KEY
XAI_API_KEY: str = os.getenv( 'XAI_API_KEY', '' )
MISTRAL_API_KEY: str = os.getenv( 'MISTRAL_API_KEY', '' )

# ------ LOGGING  -------------------

LOG_DIR: Path = Path( os.getenv( 'LOG_DIR' ) or ROOT_DIR / 'logging' ).resolve( )
LOG_PATH: str = os.getenv( 'LOG_PATH' ) or str( LOG_DIR / 'Exceptions.db' )
LOG_FILE: str = os.getenv( 'LOG_FILE' ) or 'Exceptions'

# ------ MODELS  -------------------

GPT_MODELS = [ 'gpt-5.6-sol', 'gpt-5.6-luna', 'gpt-5-mini', 'gpt-5-nano', 'gpt-4.1',
		'gpt-4.1-mini', ]

GEMINI_MODELS = [ 'gemini-3.7-flash', 'gemini-3.6-flash', 'gemini-3.5-flash',
		'gemini-3.5-flash-lite', 'gemini-3.1-pro-preview', 'gemini-3.1-flash-lite',
		'gemini-3-flash-preview', 'gemini-2.5-pro', 'gemini-2.5-flash', 'gemini-2.5-flash-lite', ]

GROK_MODELS = [ 'grok-4.6', 'grok-4.5', 'grok-4.3', 'grok-4.20-multi-agent',
		'grok-4.20-multi-agent-latest', ]

CLAUDE_MODELS = [ 'claude-fable-5', 'claude-opus-5', 'claude-opus-4-8', 'claude-opus-4-7',
		'claude-opus-4-6', 'claude-sonnet-5', 'claude-sonnet-4-6', 'claude-sonnet-4-5-20250929',
		'claude-haiku-4-5-20251001', ]

MISTRAL_MODELS = [ 'mistral-medium-latest', 'mistral-large-latest',
		'mistral-small-latest', 'codestral-latest',
		'ministral-14b-latest', 'ministral-8b-latest', 'ministral-3b-latest', ]
