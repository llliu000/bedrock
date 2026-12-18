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
'use client'

import { useId } from 'react'
import type { Control } from 'react-hook-form'
import { useTranslation } from 'react-i18next'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import {
  FormControl,
  FormDescription,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from '@/components/ui/form'
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { SettingsSwitchField } from '@/features/system-settings/components/settings-form-layout'

import {
  BEDROCK_CAPABILITY_KEYS,
  CHANNEL_POOL_OPTIONS,
  CHANNEL_POOL_UNSET,
  capabilityOverride,
  parseCapabilitiesJSON,
  resetCapabilityOverrides,
  setCapabilityOverride,
  type BedrockCapabilityKey,
} from '../lib/bedrock-channel-settings'
import type { ChannelFormValues } from '../lib/channel-form'

const CAPABILITY_LABEL_KEYS: Record<BedrockCapabilityKey, string> = {
  native_pdf: 'Native PDF',
  native_tools: 'Native tools',
  fine_grained_tool_streaming: 'Fine-grained tool streaming',
  computer_use: 'Computer use',
  safeguards: 'Safeguards',
  prompt_cache: 'Prompt caching',
  thinking: 'Thinking',
  fallback_on_5xx: '5xx fallback',
}

interface BedrockChannelSettingsFieldsProps {
  control: Control<ChannelFormValues>
  disabled?: boolean
}

export function BedrockChannelSettingsFields(
  props: BedrockChannelSettingsFieldsProps
) {
  const { t } = useTranslation()
  const crossMappingId = useId()

  return (
    <>
      <FormField
        control={props.control}
        name='pool'
        render={({ field }) => {
          const current = field.value?.trim() ?? ''
          const items = [
            { value: CHANNEL_POOL_UNSET, label: t('Not configured') },
            ...CHANNEL_POOL_OPTIONS.map((pool) => ({
              value: pool,
              label: pool,
            })),
          ]
          if (
            current &&
            !CHANNEL_POOL_OPTIONS.some((pool) => pool === current)
          ) {
            items.push({ value: current, label: current })
          }
          return (
            <FormItem>
              <FormLabel>{t('Upstream pool')}</FormLabel>
              <Select
                disabled={props.disabled}
                items={items}
                value={current || CHANNEL_POOL_UNSET}
                onValueChange={(value) =>
                  field.onChange(value === CHANNEL_POOL_UNSET ? '' : value)
                }
              >
                <FormControl>
                  <SelectTrigger className='w-full'>
                    <SelectValue />
                  </SelectTrigger>
                </FormControl>
                <SelectContent alignItemWithTrigger={false}>
                  <SelectGroup>
                    {items.map((item) => (
                      <SelectItem key={item.value} value={item.value}>
                        {item.label}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
              <FormDescription>
                {t(
                  'Maps canonical Claude model names to the upstream names of the selected pool. Leave unset to keep the channel model names unchanged.'
                )}
              </FormDescription>
              <FormMessage />
            </FormItem>
          )
        }}
      />
      <FormField
        control={props.control}
        name='capabilities'
        render={({ field }) => {
          const overrides = parseCapabilitiesJSON(field.value)
          const hasDisplayedOverrides = BEDROCK_CAPABILITY_KEYS.some((key) =>
            Object.hasOwn(overrides, key)
          )
          return (
            <FormItem>
              <div className='flex items-center justify-between gap-2'>
                <FormLabel>{t('Bedrock channel capabilities')}</FormLabel>
                <Button
                  type='button'
                  variant='ghost'
                  size='sm'
                  disabled={props.disabled || !hasDisplayedOverrides}
                  onClick={() =>
                    field.onChange(resetCapabilityOverrides(field.value))
                  }
                >
                  {t('Reset to pool defaults')}
                </Button>
              </div>
              <div
                role='group'
                aria-label={t('Bedrock channel capabilities')}
                className='grid gap-2 sm:grid-cols-2'
              >
                {BEDROCK_CAPABILITY_KEYS.map((key) => {
                  const override = capabilityOverride(field.value, key)
                  return (
                    <label
                      key={key}
                      className='flex items-start gap-2 rounded-md border px-3 py-2 text-sm'
                    >
                      <Checkbox
                        checked={override === true}
                        indeterminate={override === undefined}
                        disabled={props.disabled}
                        onCheckedChange={(checked) =>
                          field.onChange(
                            setCapabilityOverride(
                              field.value,
                              key,
                              checked === true
                            )
                          )
                        }
                        className='mt-0.5'
                      />
                      <span className='min-w-0'>
                        <span className='block font-medium'>
                          {t(CAPABILITY_LABEL_KEYS[key])}
                        </span>
                        <span
                          aria-hidden='true'
                          className='text-muted-foreground block font-mono text-xs'
                        >
                          {key}
                        </span>
                      </span>
                    </label>
                  )
                })}
              </div>
              <FormDescription>
                {t(
                  'Checked enables the capability, unchecked disables it, and a mixed checkbox inherits the selected pool model matrix. Explicit values are stored as a JSON object; other capability keys are preserved.'
                )}
              </FormDescription>
              <FormMessage />
            </FormItem>
          )
        }}
      />
      <FormField
        control={props.control}
        name='allow_cross_fingerprint_mapping'
        render={({ field }) => (
          <SettingsSwitchField
            controlId={crossMappingId}
            className='px-4 py-3'
            label={t('Allow cross-fingerprint model mapping')}
            description={t(
              'Allow model_mapping to target a different model fingerprint or a custom upstream model name. Off rejects mappings that change the model.'
            )}
            checked={field.value === true}
            onCheckedChange={field.onChange}
            disabled={props.disabled}
          />
        )}
      />
    </>
  )
}
