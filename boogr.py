'''
  ******************************************************************************************
      Assembly:                Fonky
      Filename:                boogr.py
      Author:                  Terry D. Eppler
      Created:                 05-31-2022

      Last Modified By:        Terry D. Eppler
      Last Modified On:        05-01-2026
  ******************************************************************************************
  <copyright file="boogr.py" company="Terry D. Eppler">

	 boogr.py

     Permission is hereby granted, free of charge, to any person obtaining a copy
     of this software and associated documentation files (the “Software”),
     to deal in the Software without restriction,
     including without limitation the rights to use,
     copy, modify, merge, publish, distribute, sublicense,
     and/or sell copies of the Software,
     and to permit persons to whom the Software is furnished to do so,
     subject to the following conditions:

     The above copyright notice and this permission notice shall be included in all
     copies or substantial portions of the Software.

     THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
     INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
     FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
     IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
     DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
     ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
     DEALINGS IN THE SOFTWARE.

     You can contact me at:  terryeppler@gmail.com or eppler.terry@epa.gov

  </copyright>
  <summary>
    Provides exception wrapping and SQLite-backed exception logging for Fonky.

    Purpose:
        Defines the lightweight Error wrapper used throughout Fonky exception handlers and the
        Logger utility used to persist wrapped exception details to the configured SQLite logging
        database. The module centralizes error metadata capture so fetchers, loaders, processors,
        scrapers, and tool adapters can report failures consistently without duplicating database
        setup or traceback extraction logic.
  </summary>
  ******************************************************************************************
  '''
from __future__ import annotations

import os
import re
import sqlite3
import traceback
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, List
from urllib.parse import quote, quote_plus

from . import config as cfg

HEADLESS = ("STREAMLIT_SERVER_RUNNING" in os.environ
            or "streamlit" in os.environ.get( "PYTHONPATH", "" ).lower( ))

def redact_credentials( text: str, recognize_fields: bool=True ) -> str:
	"""Redact configured credentials and recognizable authentication values.

	Purpose:
		Protects diagnostic text and serialized request metadata at an output boundary.
		Recognizes configured secrets, their URL-encoded representations, common
		credential assignments, authorization tokens, and NASA FIRMS map-key paths.

	Args:
		text (str): Text to protect; an empty string is valid.
		recognize_fields (bool): Redact recognizable credential fields as well as configured
			secrets. Disable for arbitrary document bodies to preserve unrelated content.

	Returns:
		str: Text with recognized credential values replaced by a redaction marker.
	"""
	secrets = (
		cfg.AIRNOW_API_KEY, cfg.CLAUDE_API_KEY, cfg.CONGRESS_API_KEY,
		cfg.CHROMA_API_KEY, cfg.CENSUS_API_KEY, cfg.DATAGOV_API_KEY,
		cfg.GEOAPIFY_API_KEY, cfg.GEOCODING_API_KEY, cfg.GEMINI_API_KEY,
		cfg.GOOGLE_API_KEY, cfg.GOVINFO_API_KEY, cfg.GOOGLE_WEATHER_API_KEY,
		cfg.HUGGINGFACE_API_KEY, cfg.IPINFO_API_KEY, cfg.OPENAI_API_KEY,
		cfg.PINECONE_API_KEY, cfg.LANGSMITH_API_KEY, cfg.LLAMAINDEX_API_KEY,
		cfg.LLAMACLOUD_API_KEY, cfg.MISTRAL_API_KEY, cfg.NASA_API_KEY,
		cfg.NASA_EARTHDATA_TOKEN, cfg.NEWS_API_KEY, cfg.THENEWS_API_KEY,
		cfg.WEATHERAPI_API_KEY, cfg.XAI_API_KEY, cfg.O365_CLIENT_SECRET,
		cfg.OPENAQ_API_KEY, cfg.OPENSKY_API_CREDENTIALS, cfg.OPENSKY_API_CLIENT_SECRET,
		cfg.SOCRATA_API_KEY, cfg.HEALTHDATA_API_KEY, cfg.USGS_WATERDATA_API_KEY,
		cfg.FIRMS_MAP_KEY, cfg.PURPLEAIR_API_KEY, cfg.SKY_MAP_TOKEN )
	values = { representation for secret in secrets if secret
		for representation in (secret, quote( secret, safe='' ), quote_plus( secret )) }
	if values:
		pattern = '|'.join( re.escape( value ) for value in sorted( values, key=len, reverse=True ) )
		text = re.sub( pattern, '[REDACTED]', text )
	if not recognize_fields:
		return text
	text = re.sub(
		r"(?i)(\b(?:api[_-]?key|api[_-]?token|map[_-]?key|access[_-]?token|refresh["
		r"_-]?token|client[_-]?secret|password|token|x-app-token|x-api-key)['\"]?\s*[:=]\s*["
		r"'\"]?)([^&\s'\"<>,;}]+)",
		r'\1[REDACTED]', text )
	text = re.sub( r'(?i)([?&]key=)[^&\s\'"#]+', r'\1[REDACTED]', text )
	text = re.sub( r'(?i)(\b(?:Bearer|Basic)\s+)[A-Za-z0-9._~+/=-]+', r'\1[REDACTED]', text )
	text = re.sub( r'(?i)(https?://)[^/\s@]+@', r'\1[REDACTED]@', text )
	text = re.sub(
		r'(?i)(https?://firms\.modaps\.eosdis\.nasa\.gov/api/('
		r'?:area/csv|data_availability/csv|country/csv|data_availability)/)[^/\s?#]+',
		r'\1[REDACTED]', text )
	return text


class Error( Exception ):
	"""Wrap an exception with application-specific diagnostic metadata.

	Purpose:
		Captures the original exception, traceback text, optional heading, cause, module name,
		and method signature used by Fonky exception handlers. The wrapper provides a stable
		object that can be raised by calling code and written by the Logger without requiring
		each caller to format traceback details manually.

	Attributes:
		exception (Exception): Original exception instance being wrapped.
		heading (str | None): Optional display heading associated with the error.
		cause (str | None): Logical component or class responsible for the failure.
		method (str | None): Stable method or function signature where the failure occurred.
		module (str | None): Source module where the failure occurred.
		type (type): Type of the original exception.
		message (str): Original exception message with recognized credentials redacted.
		trace (str): Formatted traceback with recognized credentials redacted.
		info (str): Combined exception type and redacted traceback text.
		logged (bool): Whether this error has already been persisted successfully.
	"""
	
	exception: Exception
	heading: str | None
	cause: str | None
	method: str | None
	module: str | None
	type: type[ Exception ]
	message: str
	trace: str
	info: str
	logged: bool
	
	def __init__( self, error: Exception, heading: str | None = None, cause: str | None = None,
		method: str | None = None, module: str | None = None ) -> None:
		"""Initialize the error wrapper.

		Purpose:
			Initializes the wrapper with the original exception and optional diagnostic metadata.
			The constructor captures traceback information immediately so downstream logging can
			persist the same failure context even after control has moved out of the original
			exception handler.

		Args:
			error (Exception): Original exception instance being wrapped.
			heading (str): Optional display heading associated with the error.
			cause (str): Logical component or class responsible for the failure.
			method (str): Stable method or function signature where the failure occurred.
			module (str): Source module where the failure occurred.
		"""
		super( ).__init__( )
		self.exception = error
		self.heading = heading
		self.cause = cause
		self.method = method
		self.module = module
		self.type = type( error )
		self.message = redact_credentials( str( error ) )
		self.trace = redact_credentials( ''.join( traceback.format_exception( error ) ) )
		self.info = str( self.type ) + ': \r\n \r\n' + self.trace
		self.logged = False
	
	def __str__( self ) -> str:
		"""Return the captured diagnostic text.

		Purpose:
			Returns the formatted exception information captured when the wrapper was created.
			This representation supports direct display, logging, and debugging without requiring
			callers to inspect individual metadata fields.

		Returns:
			Captured exception information when available.
		"""
		return self.info
	
	def __dir__( self ) -> List[ str ]:
		"""Return the public diagnostic member names.

		Purpose:
			Provides a stable member list for inspectors, debuggers, user-interface tooling, and
			interactive sessions that need to display the important diagnostic fields carried by
			the wrapper.

		Returns:
			Ordered diagnostic member names exposed by the wrapper.
		"""
		return [ 'exception', 'heading', 'cause', 'method', 'module', 'type', 'message',
			'trace', 'info', 'logged' ]

class Logger( ):
	"""Persist wrapped exception details to the configured SQLite logging database.

	Purpose:
		Provides a small application logger that writes Error metadata to the SQLite database
		identified by ``config.LOG_PATH`` and the table identified by ``config.LOG_FILE``. The
		class creates the logging directory and table as needed, then records exception cause,
		module, method, message, diagnostic information, traceback text, and creation time.

	Attributes:
		path (Path): Filesystem path to the SQLite logging database.
		table (str): SQLite table name used for persisted exception records.
		query (str | None): SQL statement prepared for the active logging operation.
		values (tuple[Any, ...] | None): Values prepared for the active logging operation.
	"""
	
	path: Path
	table: str
	query: str | None
	values: tuple[ Any, ... ] | None

	def __init__( self ) -> None:
		"""Initialize the logger.

		Purpose:
			Initializes the logger from the central Fonky configuration and prepares local state
			used by later write operations. The constructor does not open a persistent database
			connection; connections are created only for bounded setup and write operations.
		"""
		self.path = Path( cfg.LOG_PATH ).resolve( )
		self.table = cfg.LOG_FILE or 'Exceptions'
		self.query = None
		self.values = None
	
	def __dir__( self ) -> List[ str ]:
		"""Return the public logger member names.

		Purpose:
			Provides a stable member list for inspection and debugging of logger configuration,
			including the configured path, table name, and write helper methods.

		Returns:
			Ordered logger member names.
		"""
		return [ 'path', 'table', 'query', 'values', 'create_table', 'write' ]
	
	def create_table( self ) -> None:
		"""Create the exception table when it does not already exist.

		Purpose:
			Ensures the logging directory and SQLite exception table exist before an exception
			record is written. The schema stores stable diagnostic fields used by Fonky modules
			and avoids raising setup failures back into application exception handlers.
		"""
		try:
			self.path.parent.mkdir( parents=True, exist_ok=True )
			self.query = f'''
				CREATE TABLE IF NOT EXISTS "{self.table.replace( chr( 34 ), chr( 34 ) * 2 )}" (
					id INTEGER PRIMARY KEY AUTOINCREMENT,
					created TEXT,
					cause TEXT,
					module TEXT,
					method TEXT,
					message TEXT,
					info TEXT,
					trace TEXT
				)
			'''
			with closing( sqlite3.connect( self.path ) ) as connection:
				connection.execute( self.query )
				connection.commit( )
		except Exception:
			return None
	
	def write( self, error: Error ) -> None:
		"""Write an error record to the logging database.

		Purpose:
			Persists a wrapped Error object to the configured SQLite database using the standard
			Fonky exception schema. Logging is intentionally failure-safe: a database or filesystem
			failure during logging is suppressed so it does not mask the original application error.
			An Error instance is persisted at most once after a successful write.

		Args:
			error (Error): Wrapped exception object containing diagnostic metadata to persist.
		"""
		try:
			if error.logged:
				return None
			self.create_table( )
			self.query = f'''
				INSERT INTO "{self.table.replace( chr( 34 ), chr( 34 ) * 2 )}" (
					created,
					cause,
					module,
					method,
					message,
					info,
					trace
				)
				VALUES (?, ?, ?, ?, ?, ?, ?)
			'''
			self.values = (
					datetime.now( ).isoformat( timespec='seconds' ),
					error.cause,
					error.module,
					error.method,
					error.message,
					error.info,
					error.trace,
			)
			with closing( sqlite3.connect( self.path ) ) as connection:
				connection.execute( self.query, self.values )
				connection.commit( )
			error.logged = True
		except Exception:
			return None