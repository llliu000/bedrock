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
/**
 * Channel capability keys exposed by the Bedrock Claude validation layer.
 * The names match relay/bedrock/fingerprint.go and the backend channel
 * setting contract.
 */
export const BEDROCK_CAPABILITY_KEYS = [
  'native_pdf',
  'native_tools',
  'fine_grained_tool_streaming',
  'computer_use',
  'safeguards',
  'prompt_cache',
  'thinking',
  'fallback_on_5xx',
] as const

export type BedrockCapabilityKey = (typeof BEDROCK_CAPABILITY_KEYS)[number]

/** Upstream pool names accepted by modelfingerprint.ValidPool. */
export const CHANNEL_POOL_OPTIONS = ['ccmax', 'kiro', 'bedrock'] as const

/** Select sentinel for an unset pool (the form stores ''). */
export const CHANNEL_POOL_UNSET = '__unset__'

/**
 * Parses the capabilities form field (a JSON object stored as a string).
 * Invalid or non-object values yield an empty object; the schema rejects
 * invalid JSON before submit so reading never throws.
 */
export function parseCapabilitiesJSON(
  raw: string | undefined
): Record<string, unknown> {
  if (!raw?.trim()) {
    return {}
  }
  try {
    const parsed: unknown = JSON.parse(raw)
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>
    }
  } catch {
    // The form schema reports invalid JSON before submit.
  }
  return {}
}

/** Returns the explicit boolean override, or undefined when the key is unset. */
export function capabilityOverride(
  raw: string | undefined,
  key: string
): boolean | undefined {
  const value = parseCapabilitiesJSON(raw)[key]
  return typeof value === 'boolean' ? value : undefined
}

/**
 * Stores an explicit true/false override while keeping every other key,
 * including capabilities that are not shown in the form.
 */
export function setCapabilityOverride(
  raw: string | undefined,
  key: string,
  enabled: boolean
): string {
  return JSON.stringify({ ...parseCapabilitiesJSON(raw), [key]: enabled })
}

/**
 * Removes the displayed capability overrides (back to pool defaults) while
 * preserving keys this form does not know about.
 */
export function resetCapabilityOverrides(raw: string | undefined): string {
  const record = parseCapabilitiesJSON(raw)
  for (const key of BEDROCK_CAPABILITY_KEYS) {
    delete record[key]
  }
  return Object.keys(record).length > 0 ? JSON.stringify(record) : ''
}
