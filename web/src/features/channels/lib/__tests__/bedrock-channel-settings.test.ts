/*
Copyright (C) 2023-2026 QuantumNous

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.

For commercial licensing, please contact support@quantumnous.com
*/
import { expect, test } from 'vitest'

import { channelSchema } from '../../types'
import {
  BEDROCK_CAPABILITY_KEYS,
  CHANNEL_POOL_OPTIONS,
  capabilityOverride,
  parseCapabilitiesJSON,
  resetCapabilityOverrides,
  setCapabilityOverride,
} from '../bedrock-channel-settings'
import {
  channelFormSchema,
  transformChannelToFormDefaults,
  transformFormDataToCreatePayload,
} from '../channel-form'

function channelWithSetting(setting: string) {
  return channelSchema.parse({
    id: 9,
    type: 14,
    name: 'Claude Kiro',
    key: 'test-key',
    status: 1,
    created_time: 1,
    test_time: 0,
    response_time: 0,
    balance_updated_time: 0,
    models: 'claude-sonnet-4.5',
    group: 'default',
    setting,
  })
}

test('bedrock profile, pool and capabilities round-trip without dropping unknown settings', () => {
  const setting = JSON.stringify({
    bedrock_claude_validation: true,
    bedrock_profile: 'claude-bedrock-v1',
    pool: 'kiro',
    capabilities: { native_pdf: true, native_tools: false },
    some_future_option: { keep: true },
  })
  const defaults = transformChannelToFormDefaults(channelWithSetting(setting))
  expect(defaults.bedrock_profile).toBe('claude-bedrock-v1')
  expect(defaults.pool).toBe('kiro')
  expect(JSON.parse(defaults.capabilities ?? '{}')).toEqual({
    native_pdf: true,
    native_tools: false,
  })

  const form = channelFormSchema.parse(defaults)
  const payload = transformFormDataToCreatePayload(form).channel
  const saved = JSON.parse(payload.setting ?? '{}')
  expect(saved).toMatchObject({
    bedrock_claude_validation: true,
    bedrock_profile: 'claude-bedrock-v1',
    pool: 'kiro',
    capabilities: { native_pdf: true, native_tools: false },
    some_future_option: { keep: true },
  })
})

test('capability overrides keep unknown keys and expose explicit boolean state', () => {
  expect(BEDROCK_CAPABILITY_KEYS).toEqual([
    'native_pdf',
    'native_tools',
    'fine_grained_tool_streaming',
    'computer_use',
    'safeguards',
    'prompt_cache',
    'thinking',
    'fallback_on_5xx',
  ])
  expect(CHANNEL_POOL_OPTIONS).toEqual(['ccmax', 'kiro', 'bedrock'])

  const raw = JSON.stringify({
    native_pdf: true,
    prompt_cache: false,
    custom_key: { keep: true },
  })
  expect(parseCapabilitiesJSON(raw)).toEqual({
    native_pdf: true,
    prompt_cache: false,
    custom_key: { keep: true },
  })
  expect(capabilityOverride(raw, 'native_pdf')).toBe(true)
  expect(capabilityOverride(raw, 'prompt_cache')).toBe(false)
  expect(capabilityOverride(raw, 'thinking')).toBeUndefined()

  const updated = JSON.parse(
    setCapabilityOverride(raw, 'thinking', true)
  ) as Record<string, unknown>
  expect(updated).toEqual({
    native_pdf: true,
    prompt_cache: false,
    custom_key: { keep: true },
    thinking: true,
  })
  expect(parseCapabilitiesJSON('not-json')).toEqual({})
  expect(
    JSON.parse(
      resetCapabilityOverrides(
        JSON.stringify({ native_pdf: true, prompt_cache: false, hidden: 1 })
      )
    )
  ).toEqual({ hidden: 1 })
  expect(resetCapabilityOverrides(JSON.stringify({ native_pdf: true }))).toBe(
    ''
  )
})

test('cross-fingerprint mapping round-trips and clears when switched off', () => {
  const setting = JSON.stringify({
    bedrock_claude_validation: true,
    allow_cross_fingerprint_mapping: true,
    some_future_option: 'keep',
  })
  const defaults = transformChannelToFormDefaults(channelWithSetting(setting))
  expect(defaults.allow_cross_fingerprint_mapping).toBe(true)

  const form = channelFormSchema.parse(defaults)
  const payload = transformFormDataToCreatePayload(form).channel
  expect(JSON.parse(payload.setting ?? '{}')).toMatchObject({
    bedrock_claude_validation: true,
    allow_cross_fingerprint_mapping: true,
    some_future_option: 'keep',
  })

  const cleared = channelFormSchema.parse({
    ...defaults,
    pool: '',
    allow_cross_fingerprint_mapping: false,
    capabilities: '',
  })
  const clearedSetting = JSON.parse(
    transformFormDataToCreatePayload(cleared).channel.setting ?? '{}'
  )
  expect(clearedSetting.allow_cross_fingerprint_mapping).toBeUndefined()
  expect(clearedSetting.pool).toBeUndefined()
  expect(clearedSetting.capabilities).toBeUndefined()
  expect(clearedSetting.some_future_option).toBe('keep')
})
