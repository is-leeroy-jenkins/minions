"""
    ******************************************************************************************
      Assembly:                minions
      Filename:                results.py
      Author:                  Terry D. Eppler
      Created:                 11-29-2026

      Last Modified By:        Terry D. Eppler
      Last Modified On:        11-29-2026
    ******************************************************************************************
    <copyright file="results.py" company="Terry D. Eppler">

         results.py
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
        Shared structured tool-result conversion for Minions.

        Purpose:
            Preserves native tool data at the provider JSON boundary without
            importing optional Fonky, pandas, or NumPy dependencies.
    </summary>
    ******************************************************************************************
"""
from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from datetime import date, datetime
from pydantic import BaseModel


def serialize_value( value: object ) -> object:
	"""Convert a tool result into a JSON-compatible value.

	Purpose:
		Preserves structured data without a JSON round-trip. Converts missing observations
		to None, rejects infinity and unsupported precision, and consumes finite iterators.
		Provider callers own exception handling and final JSON encoding.

	Args:
		value (object): Tool result, including null, false, zero and empty collections.

	Returns:
		object: JSON-compatible value with structured data preserved.

	Raises:
		TypeError: If a value has no supported JSON representation.
		ValueError: If infinity, ambiguous DataFrame columns or unsupported precision occurs.
		RecursionError: If a result contains a circular reference.
		Exception: If an underlying iterator or model conversion fails.
	"""
	# Fonky response conversion
	if 'fonky.models' in sys.modules and isinstance( value, sys.modules[ 'fonky.models' ].Result ):
		return serialize_value( value.to_tool_dict( ) )

	# Pandas records and missing observations
	if 'pandas' in sys.modules:
		pd = sys.modules[ 'pandas' ]
		if value is pd.NA or value is pd.NaT:
			return None
		if isinstance( value, pd.DataFrame ):
			if not value.columns.is_unique:
				raise ValueError( 'DataFrame columns must be unique!' )
			df_result = value.rename( columns=str ) if any( not isinstance( name, str ) for name in value.columns ) else value
			if df_result is not value and not df_result.columns.is_unique:
				raise ValueError( 'DataFrame column names must be unique in JSON!' )
			return serialize_value( df_result.to_dict( orient='records' ) )

	# NumPy values and precision
	if 'numpy' in sys.modules:
		np = sys.modules[ 'numpy' ]
		if isinstance( value, np.ndarray ):
			if value.dtype.kind == 'M':
				return serialize_value( value[ ( ) ] ) if value.ndim == 0 else [ serialize_value( item ) for item in value ]
			return serialize_value( value.tolist( ) )
		if isinstance( value, np.datetime64 ):
			return None if np.isnat( value ) else np.datetime_as_string( value ).item( )
		if isinstance( value, np.floating ):
			if np.isnan( value ):
				return None
			if np.isinf( value ):
				raise ValueError( 'Infinite tool result values are not supported!' )
			if np.finfo( value.dtype ).nmant > np.finfo( float ).nmant:
				raise ValueError( 'Extended-precision NumPy values are not supported!' )
		if isinstance( value, np.generic ):
			result = value.item( )
			if isinstance( result, np.generic ):
				raise TypeError( f'Unsupported NumPy tool result type: {type( value ).__name__}!' )
			return serialize_value( result )

	# Native scalar values
	if value is None or isinstance( value, ( str, bool, int ) ):
		return value
	if isinstance( value, float ):
		if math.isnan( value ):
			return None
		if math.isinf( value ):
			raise ValueError( 'Infinite tool result values are not supported!' )
		return value

	# Structured collections
	if isinstance( value, dict ):
		return { key: serialize_value( item ) for key, item in value.items( ) }
	if isinstance( value, ( list, tuple, Iterator ) ):
		return [ serialize_value( item ) for item in value ]

	# Model and temporal conversion
	if isinstance( value, BaseModel ):
		return serialize_value( value.model_dump( mode='json' ) )
	if isinstance( value, ( date, datetime ) ):
		return value.isoformat( )
	raise TypeError( f'Unsupported tool result type: {type( value ).__name__}!' )
