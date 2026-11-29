import { Component, ChangeDetectionStrategy, output, input, inject, signal, computed, effect, untracked, DestroyRef, ViewChild } from '@angular/core';
import { TitleCasePipe } from '@angular/common';
import { ReactiveFormsModule, FormBuilder, FormGroup, FormControl, FormArray, Validators, type AbstractControl, type ValidationErrors } from '@angular/forms';
import { DatasetService } from '../../../services/dataset';
import { DatasetStore } from '../../../state/dataset.store';
import { nextTriggerWord } from '../../../shared/trigger-word';
import { isTruthyFlag } from '../../../shared/truthy-flag';
import { OwnedLatch } from '../../../shared/owned-latch';
import { ToastService } from '../../../services/toast';
import { SystemService, VRAMReport } from '../../../services/system.service';
import type { TrainingEstimate, TrainingConfig } from '../../../services/job';
import { ConfigHelpService } from '../../../services/config-help.service';
import { ModelService } from '../../../services/model.service';
import { RegistryStore } from '../../../state/registry.store';

import { Subscription } from 'rxjs';
import { debounceTime } from 'rxjs/operators';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

import { TrainingTemplateSelectorComponent } from '../training-template-selector/training-template-selector';
import { VramBudgetCardComponent } from '../vram-budget-card/vram-budget-card';
import { DynamicFormFieldComponent } from '../dynamic-form-field/dynamic-form-field';
import { DynamicFormGroupComponent } from '../dynamic-form-group/dynamic-form-group';
import { AdvancedVramCardComponent } from '../advanced-vram-card/advanced-vram-card';
import { TargetLayersCardComponent } from '../target-layers-card/target-layers-card';
import { AdaptiveTargetingCardComponent } from '../adaptive-targeting-card/adaptive-targeting-card';
import { OverlayStore } from '../../../state/overlay.store';
import { ModelSourceOverride } from '../../../services/model.service';
import { ModelCapabilitiesService, ModelCapabilities, isFieldHidden } from '../../../services/model-capabilities.service';
import { SchemaNode, SchemaProp, collapseNullableUnion, coerceConfigNumbers } from '../schema-node';
import type { ModelDefinition } from '../../../screens/training-screen/training-screen';
import { VramEstimationService } from './vram-estimation.service';
import { TemplateAutosaveService } from './template-autosave.service';

/**
 * Flat descriptor for one config segment, surfaced to the training-screen
 * shell (B3) so it can render a scroll-spy table of contents. Built in DOM
 * order by the `segments` computed.
 */
export interface TrainingSegment {
  id: string;       // segmentId(label)
  label: string;    // display name
  sub: string;      // one-line summary ('' if none)
  status: 'success' | 'warning' | 'idle' | null;
}

/**
 * `capabilities.distillation` of a distilled definition (backend `_distillation_descriptor`):
 * the handlings it allows in display order, the default, and the guidance target each guidance
 * handling starts from.
 */
export interface DistillationDescriptor {
  step: boolean;
  guidance: boolean;
  handlings: string[];
  default_handling: string;
  has_training_adapter: boolean;
  guidance_scale_defaults: Record<string, number | null>;
  guidance_schedules: string[];
  /** The schedule each guidance handling starts from (absent: `default_guidance_schedule`). */
  guidance_schedule_defaults?: Record<string, string>;
  default_guidance_schedule: string;
}

@Component({
  selector: 'app-training-dynamic-config',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  providers: [VramEstimationService, TemplateAutosaveService],
  imports: [TitleCasePipe, ReactiveFormsModule, TrainingTemplateSelectorComponent, VramBudgetCardComponent, AdvancedVramCardComponent, DynamicFormFieldComponent, DynamicFormGroupComponent, TargetLayersCardComponent, AdaptiveTargetingCardComponent],
  template: `
    @if (schema()) {
      <form [formGroup]="form" (ngSubmit)="onSubmit()" class="flex flex-col gap-3.5 isolate">
        

        <!-- Template Selection Child Component -->
        <app-training-template-selector
          [availableModels]="availableModels()"
          [selectedDefinitionId]="selectedDefinition()?.id || null"
          [currentFormConfig]="form.value"
          [projectId]="projectId()"
          (templateApplied)="onTemplateApplied($event)">
        </app-training-template-selector>



        <!-- Model Selection Section (hardcoded) -->
        <section [id]="segmentId('Model Selection')" class="card ts-segment" [style.scrollMarginTop.px]="24">
          <div class="card-head">
              <div class="card-title" style="padding:0">
                <span class="w-[3px] h-3.5 bg-brand rounded-sm shrink-0"></span>
                Model Selection
                @if (segmentSummary('Model Selection')) {
                  <span class="ts-segment-sub">{{ segmentSummary('Model Selection') }}</span>
                }
              </div>

              @if (selectedDefinition(); as model) {
                <div class="flex items-center gap-2 shrink-0">
                  @if (segmentStatus('Model Selection'); as st) {
                    <span class="chip shrink-0"
                          [class.success]="st === 'success'"
                          [class.warning]="st === 'warning'"
                          [class.solid]="st === 'idle'"
                          style="padding:2px 8px">
                      @if (st === 'success') {
                        <svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
                        OK
                      } @else if (st === 'warning') {
                        <svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                        attn
                      } @else {
                        idle
                      }
                    </span>
                  }
                  @if (model.architecture_params?.['transformer.type'] === 'unified_transformer') {
                    <span class="badge-architecture"
                          title="Pixel-space Unified Transformer — different VRAM characteristics than diffusion models">
                      Unified Transformer
                    </span>
                  }
                  @if (modelSourceOverride(); as src) {
                    @if (src.source_type !== 'hf_hub') {
                      <span class="text-[9px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full cursor-default"
                            [title]="src.local_path || ''"
                            [class]="src.source_type === 'local_diffusers'
                              ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30'
                              : 'bg-amber-500/10 text-amber-400 border border-amber-500/30'">
                        {{ src.source_type === 'local_diffusers' ? 'LOCAL' : 'SAFETENSORS' }}
                      </span>
                    } @else if (src.skip_update) {
                      <span class="text-[9px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-sky-500/10 text-sky-400 border border-sky-500/30 cursor-default">
                        OFFLINE
                      </span>
                    }
                  }
                  <div class="text-[10px] font-mono text-text-disabled bg-surface-mid/20 px-3 py-1 rounded-theme-md">
                     ID: <span class="text-brand-light">{{ model.id }}</span>
                  </div>
                  <button type="button" (click)="openSourceConfigModal(); $event.preventDefault()"
                          data-testid="model-source-config-btn"
                          title="Configure model source"
                          class="p-1.5 bg-surface-mid/40 hover:bg-surface-high text-text-subtle hover:text-brand rounded-theme-md border border-surface-mid/50 transition-all">
                    <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                      <path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>
                      <circle cx="12" cy="12" r="3"/>
                    </svg>
                  </button>
                </div>
              }
          </div>

          <div class="card-body">
          <div class="grid grid-cols-2 gap-3.5">
            <!-- Dynamic quantization and model fields from MODEL_SELECTION group -->
            @for (prop of modelSelectionProps(); track prop.key) {
              @if (!shouldHideField(prop.schema, prop.key)) {
                <div [class.md:col-span-2]="isLongInput(prop.key, prop.schema)"
                     [class.opacity-40]="isFieldDisabled(prop.schema)"
                     [class.pointer-events-none]="isFieldDisabled(prop.schema)"
                     class="flex flex-col gap-2 transition-opacity duration-200">
                  <label [for]="prop.key" class="field-label flex items-center gap-1.5">
                    {{ prop.schema.title || (prop.key | titlecase) }}
                    @if (hasHelp(prop.key)) {
                      <span class="config-help-icon" [title]="getHelpTip(prop.key)" (click)="openHelpModal(prop.key); $event.preventDefault()">?</span>
                    }
                  </label>

                  @if (isBoolean(prop.schema)) {
                    <label class="relative inline-flex items-center cursor-pointer group">
                      <input type="checkbox" [formControlName]="prop.key"
                             [attr.data-testid]="'config-checkbox-' + prop.key"
                             class="sr-only peer">
                      <div class="w-7 h-4 bg-surface-high peer-focus:outline-none peer-focus:ring-4 peer-focus:ring-brand/20 rounded-full peer peer-checked:after:translate-x-3 peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-border-subtle after:border after:rounded-full after:h-3 after:w-3 after:transition-all peer-checked:bg-brand group-hover:bg-surface-mid transition-all relative"></div>
                      <span class="ml-3 text-sm font-medium text-text-muted group-hover:text-text-secondary">Enable</span>
                    </label>
                  } @else if (isString(prop.schema) && prop.schema.enum) {
                    <select [formControlName]="prop.key"
                            [attr.data-testid]="'config-select-' + prop.key"
                            class="select">
                      @for (opt of getFilteredEnumOptions(prop); track opt.value) {
                        <option [value]="opt.value" [disabled]="opt.disabled">{{ opt.label }}</option>
                      }
                    </select>
                  } @else if (isString(prop.schema)) {
                    <input type="text" [formControlName]="prop.key"
                           [attr.data-testid]="'config-input-' + prop.key"
                           class="input">
                  }

                  @if (prop.schema.description) {
                    <p class="text-[10.5px] text-text-muted">{{ prop.schema.description }}</p>
                  }
                </div>
              }
            }
          </div>
          </div>
        </section>

        <!-- VRAM Budget — Advanced block-swapping is projected into the same card -->
        <section [id]="segmentId('VRAM Budget')" class="ts-segment" [style.scrollMarginTop.px]="24">
          <app-vram-budget-card [report]="vramReport()">
            <app-advanced-vram-card
              [definitionId]="currentDefinitionId()"
              (blockSwapChanged)="onBlockSwapChanged($event)">
            </app-advanced-vram-card>
          </app-vram-budget-card>
        </section>

        <div class="flex flex-col gap-3.5">
          @for (group of groups(); track group.name) {
            @if (!isGroupHidden(group)) {
            <section [id]="segmentId(group.name)" class="card ts-segment" [style.scrollMarginTop.px]="24">
              <!-- Group Header -->
              <div class="card-head cursor-pointer select-none"
                    (click)="toggleGroup(group.name)">
                   <div class="card-title" style="padding:0">
                     <span class="w-[3px] h-3.5 bg-brand rounded-sm shrink-0"></span>
                     {{ formatGroupName(group.name) }}
                     @if (segmentSummary(group.name)) {
                       <span class="ts-segment-sub">{{ segmentSummary(group.name) }}</span>
                     }
                   </div>
                   <div class="flex items-center gap-2 shrink-0">
                     @if (segmentStatus(group.name); as st) {
                       <span class="chip shrink-0"
                             [class.success]="st === 'success'"
                             [class.warning]="st === 'warning'"
                             [class.solid]="st === 'idle'"
                             style="padding:2px 8px">
                         @if (st === 'success') {
                           <svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
                           OK
                         } @else if (st === 'warning') {
                           <svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                           attn
                         } @else {
                           idle
                         }
                       </span>
                     }
                     <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"
                          class="text-text-disabled transition-transform duration-200" [class.rotate-180]="!isGroupCollapsed(group.name)">
                       <path d="m6 9 6 6 6-6"/>
                     </svg>
                   </div>
               </div>

              @if (!isGroupCollapsed(group.name)) {
              <div class="card-body">

              <!-- ═══════════ Custom LoRA Naming Section (General Settings only) ═══════════ -->
              @if (group.name === 'General Settings' && form.get('lora_prefix')) {
              <div class="space-y-3.5 mb-3.5">
                <div class="flex items-center gap-2">
                  <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="text-brand-light">
                    <path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>
                    <polyline points="14 2 14 8 20 8"/>
                  </svg>
                  <span class="text-xs font-bold text-text-subtle uppercase tracking-widest">LoRA Naming</span>
                </div>

                <!-- Prefix + Suffix row -->
                <div class="grid grid-cols-2 gap-3.5">
                  <!-- Prefix -->
                  <div class="flex flex-col gap-1.5">
                    <label class="field-label flex items-center gap-1.5">
                      LoRA Prefix
                      @if (hasHelp('lora_prefix')) {
                        <span class="config-help-icon" [title]="getHelpTip('lora_prefix')" (click)="openHelpModal('lora_prefix'); $event.preventDefault()">?</span>
                      }
                    </label>
                    <div class="flex gap-2">
                      <input type="text" formControlName="lora_prefix"
                             data-testid="config-input-lora_prefix"
                             placeholder="e.g. MyDataset"
                             class="input flex-1">
                      <button type="button" (click)="autofillLoraField('lora_prefix')" title="Auto-derive from dataset name"
                              data-testid="lora-prefix-wand"
                              class="p-2 bg-surface-mid hover:bg-brand/20 border border-surface-high hover:border-brand/40 rounded-theme-md text-text-muted hover:text-brand transition-all">
                        <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                          <path d="m15 4-1 2-2 1 2 1 1 2 1-2 2-1-2-1-1-2Z"/>
                          <path d="m8 11-1.5 3L3 15.5l3.5 1.5L8 20l1.5-3 3-1.5-3-1.5L8 11Z"/>
                        </svg>
                      </button>
                    </div>
                  </div>

                  <!-- Suffix -->
                  <div class="flex flex-col gap-1.5">
                    <label class="field-label flex items-center gap-1.5">
                      LoRA Suffix
                      @if (hasHelp('lora_suffix')) {
                        <span class="config-help-icon" [title]="getHelpTip('lora_suffix')" (click)="openHelpModal('lora_suffix'); $event.preventDefault()">?</span>
                      }
                    </label>
                    <div class="flex gap-2">
                      <input type="text" formControlName="lora_suffix"
                             data-testid="config-input-lora_suffix"
                             placeholder="e.g. v1"
                             class="input flex-1">
                      <button type="button" (click)="autofillLoraField('lora_suffix')" title="Auto-derive from dataset name"
                              data-testid="lora-suffix-wand"
                              class="p-2 bg-surface-mid hover:bg-brand/20 border border-surface-high hover:border-brand/40 rounded-theme-md text-text-muted hover:text-brand transition-all">
                        <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                          <path d="m15 4-1 2-2 1 2 1 1 2 1-2 2-1-2-1-1-2Z"/>
                          <path d="m8 11-1.5 3L3 15.5l3.5 1.5L8 20l1.5-3 3-1.5-3-1.5L8 11Z"/>
                        </svg>
                      </button>
                    </div>
                  </div>
                </div>

                <!-- LoRA Name + Trigger Word row -->
                <div class="grid grid-cols-2 gap-3.5">
                  <!-- LoRA Name -->
                  <div class="flex flex-col gap-1.5">
                    <label class="field-label flex items-center gap-1.5">
                      LoRA Name
                      @if (hasHelp('lora_name')) {
                        <span class="config-help-icon" [title]="getHelpTip('lora_name')" (click)="openHelpModal('lora_name'); $event.preventDefault()">?</span>
                      }
                      <span class="text-[10px] font-mono text-text-disabled bg-surface-mid/40 px-1.5 py-0.5 rounded">supports placeholders</span>
                    </label>
                    <input type="text" formControlName="lora_name"
                           data-testid="config-input-lora_name"
                           placeholder="e.g. prefix_flux_suffix"
                           class="input w-full font-mono">
                    <!-- Live Preview -->
                    @if (loraNamePreview() && loraNamePreview() !== form.get('lora_name')?.value) {
                      <div class="flex items-center gap-2 mt-0.5">
                        <span class="text-[10px] text-text-disabled uppercase tracking-wider">Preview:</span>
                        <span class="text-xs text-brand-light font-mono">{{ loraNamePreview() }}.safetensors</span>
                      </div>
                    }
                  </div>

                  <!-- Trigger Word -->
                  <div class="flex flex-col gap-1.5">
                    <label class="field-label flex items-center gap-1.5">
                      Trigger Word
                      @if (hasHelp('global_triggerword')) {
                        <span class="config-help-icon" [title]="getHelpTip('global_triggerword')" (click)="openHelpModal('global_triggerword'); $event.preventDefault()">?</span>
                      }
                    </label>
                    <div class="flex gap-2">
                      <input type="text" formControlName="global_triggerword"
                             data-testid="config-input-global_triggerword"
                             placeholder="e.g. ohwx"
                             class="input flex-1 font-mono">
                      <button type="button" (click)="autofillTriggerWord()" title="Use the dataset's trigger word, or generate one"
                              data-testid="trigger-word-wand"
                              class="p-2 bg-surface-mid hover:bg-brand/20 border border-surface-high hover:border-brand/40 rounded-theme-md text-text-muted hover:text-brand transition-all">
                        <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                          <path d="m15 4-1 2-2 1 2 1 1 2 1-2 2-1-2-1-1-2Z"/>
                          <path d="m8 11-1.5 3L3 15.5l3.5 1.5L8 20l1.5-3 3-1.5-3-1.5L8 11Z"/>
                        </svg>
                      </button>
                    </div>
                  </div>
                </div>
              </div>
              }

              <div [class]="fieldGridClass(group.name)">

                  @for (prop of group.props; track prop.key) {

                     <!-- Inline group: render all grouped toggles in one full-width row on first encounter -->
                     @if (prop.schema.inline_group && isFirstInlineGroupProp(prop.key, group.props)) {
                       <div class="md:col-span-2 flex flex-col gap-2">
                         <label class="text-xs font-bold text-text-subtle uppercase tracking-widest flex items-center gap-1.5 mb-0.5">
                           {{ prop.schema.inline_group === 'masking_toggles' ? 'Enable masking' : (prop.schema.inline_group.replace('_', ' ') | titlecase) }}
                         </label>
                         <div class="grid grid-cols-3 gap-x-6 gap-y-2">
                           @for (ip of getInlineGroupProps(prop.schema.inline_group, group.props); track ip.key) {
                             <div class="flex flex-col gap-1">
                               <div class="flex items-center gap-2.5">
                                 <label class="relative inline-flex items-center cursor-pointer group shrink-0">
                                   <input type="checkbox" [formControlName]="ip.key"
                                          [attr.data-testid]="'config-checkbox-' + ip.key"
                                          class="sr-only peer">
                                   <div class="w-7 h-4 bg-surface-high/50 border border-surface-mid rounded-full peer peer-focus:ring-2 peer-focus:ring-brand/50 peer-checked:after:translate-x-3 after:content-[''] after:absolute after:top-[1px] after:left-[2px] after:bg-white after:rounded-full after:h-3 after:w-3 after:transition-all peer-checked:bg-brand group-hover:bg-surface-mid transition-all relative"></div>
                                 </label>
                                 <span class="text-[11px] font-medium text-text-secondary flex items-center gap-1.5">
                                   {{ ip.schema.title || (ip.key | titlecase) }}
                                   @if (hasHelp(ip.key)) {
                                     <span class="config-help-icon" [title]="getHelpTip(ip.key)" (click)="openHelpModal(ip.key); $event.preventDefault()">?</span>
                                   }
                                 </span>
                               </div>
                               @if (ip.schema.description) {
                                 <p class="text-[10px] text-text-subtle italic leading-snug">{{ ip.schema.description }}</p>
                               }
                             </div>
                           }
                         </div>
                       </div>
                     }

                     <!-- Normal Grouping for non-array types (skip block_swap_sliders — rendered near VRAM card
                          — and adaptive_targeting, which has its own full-width card below) -->
                     @if (prop.schema.type !== 'array' && !shouldHideField(prop.schema, prop.key) && !prop.schema.inline_group && prop.schema.ui_type !== 'block_swap_sliders' && prop.schema.ui_type !== 'adaptive_targeting' && !loraCustomKeys.has(prop.key)) {
                         <app-dynamic-form-field
                            [style.grid-column]="isFullWidthField(prop.key, group.name) ? '1 / -1' : null"
                            [control]="getControl(prop.key)"
                            [schema]="fieldSchema(prop)"
                            [fieldKey]="prop.key"
                            [currentBackend]="form.get('backend')?.value || 'local'"
                            [outputDir]="form.get('output_dir')?.value || 'outputs'"
                            [hasHelp]="hasHelp(prop.key)"
                            [helpTip]="getHelpTip(prop.key)"
                            (helpRequested)="openHelpModal($event)"
                            (checkpointConfigLoaded)="loadExternalConfig($event)">
                         </app-dynamic-form-field>
                     }

                 <!-- Adaptive layer targeting — full-width card driven by the
                      adaptive_targeting toggle rendered above it. -->
                 @if (prop.schema.ui_type === 'adaptive_targeting' && !shouldHideField(prop.schema, prop.key)) {
                     <div class="mt-4 mb-2" style="grid-column: 1 / -1">
                         <app-adaptive-targeting-card
                             [control]="getObjectControl(prop.key)"
                             [enabled]="isAdaptiveTargetingOn()"
                             [projectId]="projectId()"
                             [configHelp]="configHelp()"
                             (helpRequested)="openHelpModal($event)">
                         </app-adaptive-targeting-card>
                     </div>
                 }

                 <!-- Array Types (Delegated to Group Component or Custom Checklists) -->
                 @if (prop.schema.type === 'array' && (prop.schema.ui_type === 'layer_checklist' || !shouldHideField(prop.schema, prop.key))) {
                    @if (prop.schema.ui_type === 'layer_checklist') {
                        <div class="md:col-span-2 mt-4 mb-2">
                            <app-target-layers-card 
                                [definitionId]="currentDefinitionId()" 
                                [control]="getArrayStringControl(prop.key)">
                            </app-target-layers-card>
                        </div>
                    } @else {
                        <app-dynamic-form-group
                            [fieldKey]="prop.key"
                            [schema]="prop.schema"
                            [rootSchema]="schema()"
                            [parentForm]="form"
                            [isVideoModel]="isVideoModel()"
                            [capabilities]="capabilities()"
                            [currentBackend]="form.get('backend')?.value || 'local'"
                            [outputDir]="form.get('output_dir')?.value || 'outputs'"
                            [configHelp]="configHelp()"
                            (arrayItemAdded)="addArrayItem($event.key, $event.schemaParam)"
                            (arrayItemRemoved)="removeArrayItem($event.key, $event.index)"
                            (helpRequested)="openHelpModal($event)"
                            (checkpointConfigLoaded)="loadExternalConfig($event)">
                        </app-dynamic-form-group>
                    }
                  }
                }
              </div>
              </div>
              }


            </section>
            }
          }
        </div>

        <!-- ── Sticky launch bar (T10/T11) ──────────────────────────────
             Pinned to the bottom of the scrolling form pane so the launch is
             reachable without scrolling to the form's end. Carries a compact
             echo of the key estimate (peak VRAM + wall time, reusing the rail
             signals) and — when the form is invalid — surfaces HOW MANY
             sections need attention with a jump-to-first-invalid affordance. -->
        <div class="ts-launch-bar" data-testid="launch-bar">
          <div class="ts-launch-estimate" aria-live="polite">
            @if (stickyWallTime(); as wt) {
              <span class="ts-launch-metric">
                <span class="ts-launch-metric-k">Wall</span>
                <span class="ts-launch-metric-v" data-testid="launch-wall-time">{{ wt }}</span>
              </span>
            }
            @if (vramReport(); as v) {
              <span class="ts-launch-metric" [class.over]="!v.fits">
                <span class="ts-launch-metric-k">Peak VRAM</span>
                <span class="ts-launch-metric-v" data-testid="launch-peak-vram">{{ stickyPeakVram() }}</span>
              </span>
            }
          </div>

          <div class="ts-launch-actions">
            @if (invalidSectionCount() > 0) {
              <button type="button"
                      class="ts-launch-attn"
                      data-testid="jump-to-invalid"
                      (click)="jumpToFirstInvalid()"
                      [attr.aria-label]="'Go to ' + firstInvalidSegment()?.label + ' — first of ' + invalidSectionCount() + ' section' + (invalidSectionCount() === 1 ? '' : 's') + ' needing attention'">
                <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                <span data-testid="invalid-count">{{ invalidSectionCount() }} section{{ invalidSectionCount() === 1 ? '' : 's' }} need{{ invalidSectionCount() === 1 ? 's' : '' }} attention</span>
                <svg xmlns="http://www.w3.org/2000/svg" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"></path><path d="m12 5 7 7-7 7"></path></svg>
              </button>
            }
            <button type="submit"
              [disabled]="!form.valid"
              data-testid="submit-config-btn"
              class="btn primary ts-launch-cta">
              Start Training Session
            </button>
          </div>
        </div>

      </form>
    }
  `,
  styleUrl: 'training-dynamic-config.css'
})
export class TrainingDynamicConfigComponent {
  schema = input<SchemaNode>(); // JSON Schema
  availableModels = input<ModelDefinition[]>([]); // New input for model list
  projectId = input<string | null>(null); // Passed down to components
  configSubmitted = output<TrainingConfig>();

  private fb = inject(FormBuilder);
  private toast = inject(ToastService);
  private systemService = inject(SystemService);
  private configHelpService = inject(ConfigHelpService);
  private modelService = inject(ModelService);
  private registryStore = inject(RegistryStore);
  private modelCapabilitiesService = inject(ModelCapabilitiesService);
  private overlay = inject(OverlayStore);
  /** Debounced VRAM/training-estimate pipeline (F-ARCH-11 extraction). Public
   *  so the shell + specs can reach the estimate signals / refresh handler. */
  readonly vramEstimation = inject(VramEstimationService);
  /** Debounced template-autosave dispatch (F-ARCH-11 extraction). */
  private templateAutosave = inject(TemplateAutosaveService);

  /**
   * Capability descriptor for the currently-selected model definition.
   * `null` => no descriptor (everything visible). Read inside shouldHideField()
   * so template re-evaluation is tracked on OnPush when capabilities load.
   */
  protected capabilities = signal<ModelCapabilities | null>(null);

  /** True when the selected model is a video model — reuses the run-level
   *  `num_frames` capability gate (is_video). Drives `video_only` per-dataset
   *  fields in the dataset config. Fail-open (no descriptor → visible). */
  protected isVideoModel = computed(() => !isFieldHidden(this.capabilities(), 'num_frames'));

  /**
   * The selected definition's distillation descriptor (`capabilities.distillation`, set by
   * `resolve_capabilities` only for a definition with a `distillation` block), or null for a
   * model that is not distilled — whose distillation fields `field_visibility` hides.
   */
  readonly distillation = computed<DistillationDescriptor | null>(() => {
    const flags = this.capabilities()?.capabilities as unknown as { distillation?: DistillationDescriptor } | undefined;
    return flags?.distillation ?? null;
  });

  /** The last guidance target the form seeded itself, so a value the user typed is never replaced. */
  private _seededGuidanceScale: number | null = null;

  /** The last guidance schedule the form seeded itself, so a schedule the user chose is kept. */
  private _seededGuidanceSchedule: string | null = null;

  /** Re-evaluates the `depends_on` controls' enabled state; set by `buildForm()`. */
  private _updateDisabledStates: (() => void) | null = null;

  // VRAM estimation — owned by VramEstimationService (F-ARCH-11). Exposed as
  // getters so template + component call sites keep using `vramReport()` /
  // `estimate()` unchanged; writes happen inside the service.
  get vramReport() { return this.vramEstimation.vramReport; }
  get estimate() { return this.vramEstimation.estimate; }
  Math = Math; // expose to template

  // Model source override
  modelSourceOverride = signal<ModelSourceOverride | null>(null);
  defaultModelPath = signal('');

  form: FormGroup = new FormGroup({});
  properties = signal<SchemaProp[]>([]);
  groups = signal<{ name: string, props: SchemaProp[] }[]>([]);
  modelSelectionProps = signal<SchemaProp[]>([]);
  nestedItemPropsMap = signal<Record<string, SchemaProp[]>>({});

  // Collapsible groups — ENGINE starts collapsed
  collapsedGroups = signal<Set<string>>(new Set(['Advanced Engine', 'Sampling', 'Expert Features']));

  // Dataset autocomplete
  availableDatasets = signal<string[]>([]);

  // LoRA Naming — keys handled by the custom section (skipped from generic @for).
  // global_triggerword is rendered next to LoRA Name (with its own magic wand),
  // so it is excluded from the generic field loop too.
  readonly loraCustomKeys = new Set(['lora_prefix', 'lora_suffix', 'lora_name', 'global_triggerword']);

  /** Live preview of the resolved LoRA filename. */
  loraNamePreview = signal<string>('');

  /** Derive a clean identifier from a dataset name (replace dashes/spaces with underscores, preserve case). */
  cleanDatasetName(): string {
    const dsArray = this.getFormArray('datasets');
    if (!dsArray || dsArray.length === 0) return '';
    const raw = dsArray.at(0)?.get('dataset_name')?.value || '';
    return raw.replace(/[-\s]+/g, '_');
  }

  /** Magic-wand click: auto-fill a lora naming field from the first dataset name. */
  autofillLoraField(fieldKey: string): void {
    const cleaned = this.cleanDatasetName();
    if (!cleaned) {
      this.toast.warning('No dataset configured yet');
      return;
    }
    this.form.get(fieldKey)?.setValue(cleaned);
  }

  // Trigger-word wand cycle state (mirrors the dataset-form modal).
  private nextTriggerStrategy = 0;
  private lastGeneratedTrigger = '';

  /** Raw name of the first configured dataset, untrimmed/uncleaned. */
  private firstDatasetName(): string {
    const dsArray = this.getFormArray('datasets');
    return dsArray && dsArray.length > 0 ? (dsArray.at(0)?.get('dataset_name')?.value || '') : '';
  }

  /**
   * Magic-wand click for the global trigger word:
   *   (a) prefer the configured dataset's stored `trigger_word` (first click on
   *       an empty field), then
   *   (b) fall back to generating one from the dataset name, cycling through the
   *       shared trigger strategies on repeat clicks for alternatives.
   */
  autofillTriggerWord(): void {
    const ctrl = this.form.get('global_triggerword');
    if (!ctrl) return;

    const dsName = this.firstDatasetName();
    const current: string = ctrl.value || '';

    // (a) Use the dataset's own trigger word, if any, on a fresh (empty) field.
    if (!current && dsName) {
      const stored = this.datasetStore.entities().find(d => d.name === dsName)?.trigger_word || '';
      if (stored) {
        ctrl.setValue(stored);
        this.lastGeneratedTrigger = '';
        this.nextTriggerStrategy = 0;
        return;
      }
    }

    // (b) Generate from the dataset name, cycling on repeat clicks.
    const raw = dsName || this.cleanDatasetName();
    if (!raw) {
      this.toast.warning('No dataset configured yet');
      return;
    }
    const continuing = current !== '' && current === this.lastGeneratedTrigger;
    const result = nextTriggerWord(raw, current, continuing ? this.nextTriggerStrategy : 0);
    if (!result) return;
    ctrl.setValue(result.trigger);
    this.lastGeneratedTrigger = result.trigger;
    this.nextTriggerStrategy = result.nextIndex;
  }

  /**
   * CSS class for a group's field grid. General Settings and Training Dynamics
   * use a 2-column grid (matching Model Selection) so their values line up as
   * two equal columns; every other group keeps the responsive 1/2/3 layout.
   */
  private readonly twoColGroups = new Set(['General Settings', 'Training Dynamics', 'Sampling', 'Advanced Engine']);
  fieldGridClass(groupName: string): string {
    const motion = 'gap-3.5 animate-in fade-in slide-in-from-top-2 duration-200';
    return this.twoColGroups.has(groupName)
      ? `grid grid-cols-2 ${motion}`
      : `grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 ${motion}`;
  }

  /** True for fields that should span the full grid width (e.g. Output folder). */
  isFullWidthField(key: string, groupName: string): boolean {
    return groupName === 'General Settings' && key === 'output_dir';
  }

  /** Resolve {placeholder} tokens in a raw lora_name string using current form values. */
  resolveLoraName(raw: string): string {
    const formValues = this.form.getRawValue();
    return raw.replace(/\{(\w+)\}/g, (_: string, key: string) => {
      const val = formValues[key];
      return val !== undefined && val !== null && val !== '' ? String(val) : `{${key}}`;
    });
  }

  /** Refresh the loraNamePreview signal from current form state. */
  private _updateLoraNamePreview(): void {
    const raw = this.form.get('lora_name')?.value || '';
    this.loraNamePreview.set(this.resolveLoraName(raw));
  }

  @ViewChild(TrainingTemplateSelectorComponent) templateSelector!: TrainingTemplateSelectorComponent;
  @ViewChild(AdvancedVramCardComponent) advancedVramCard!: AdvancedVramCardComponent;
  @ViewChild(TargetLayersCardComponent) targetLayersCard!: TargetLayersCardComponent;
  @ViewChild(AdaptiveTargetingCardComponent) adaptiveCard!: AdaptiveTargetingCardComponent;

  // Config Help System
  configHelp = signal<Record<string, { tip: string; detail: string }>>({});

  // Model selection state
  families = computed(() => [...new Set(this.availableModels().map(m => m.family))]);
  selectedFamily = signal<string>('');
  filteredDefinitions = computed(() => this.availableModels().filter(m => m.family === this.selectedFamily()));

  // Track the current definition_id reactively
  currentDefinitionId = signal<string>('');

  // Set once a Jobs-screen handoff (Reload / Save template) has been applied,
  // so the selector's one-time `auto` template apply yields to it.
  private _externalConfigApplied = false;
  private _pendingDefinitionId: string | null = null;
  private _previousModelFamily: string | null = null;
  private _previousDefinitionId: string | null = null;
  // Explicit tracking — always in sync, even after emitEvent:false reverts
  private _lastKnownModelFamily = '';
  private _lastKnownDefinitionId = '';

  selectedDefinition = computed(() => {
    const defId = this.currentDefinitionId();
    return this.availableModels().find(m => m.id === defId);
  });

  private datasetService = inject(DatasetService);
  private datasetStore = inject(DatasetStore);
  private destroyRef = inject(DestroyRef);

  // F-ARCH-8: `buildForm()` swaps `this.form` for a brand-new FormGroup on
  // every rebuild (schema change, scope switch, model-list change). The two
  // `valueChanges` subscriptions wired up right after each rebuild (see the
  // constructor effect) must be disposed before re-subscribing on the next
  // rebuild — otherwise each generation's subscription pair only clears on
  // component destroy (`takeUntilDestroyed`), leaking one pair per rebuild
  // and leaving a stale-closure hazard if anything still writes to an
  // abandoned form generation.
  private _formValueSubs: Subscription | null = null;

  // Load source override whenever definition changes
  private _sourceOverrideEffect = effect(() => {
    const defId = this.currentDefinitionId();
    if (defId) {
      this.loadSourceOverride(defId);
    } else {
      this.modelSourceOverride.set(null);
    }
  });

  // Load the field-capability descriptor whenever the SELECTED definition
  // changes. Driving this off the `currentDefinitionId` signal (rather than the
  // `definition_id` FormControl's valueChanges) is what makes capabilities
  // follow the model through EVERY path uniformly — including the ones that
  // update the control with `{ emitEvent: false }` and only sync the signal:
  //   - the model_family `depends_on` cascade (re-selects the first valid
  //     definition on a family switch) — the family-switch staleness bug;
  //   - the model-change modal "Keep" revert (restores the previous definition);
  //   - plus the ordinary definition-dropdown change, jobs-screen handoff and
  //     template apply, which all set the signal too.
  // The read of `currentDefinitionId()` is the ONLY tracked dependency; the
  // body is wrapped in `untracked()` because `_loadFieldCapabilities` writes the
  // `capabilities` signal and reads `schema()` (via applyDefinitionDefaults) —
  // tracking those would re-fire the effect on its own writes (the past
  // scope-switch freeze) and on unrelated schema changes.
  private _capabilitiesEffect = effect(() => {
    const defId = this.currentDefinitionId();
    untracked(() => this._loadFieldCapabilities(defId));
  });

  constructor() {
    this.configHelpService.getConfigHelp()
      .subscribe(data => this.configHelp.set(data));

    // Load global default model path for browse dialog
    this.modelService.getGlobalSettings().subscribe({
      next: (s) => this.defaultModelPath.set(s.default_model_path || ''),
      error: () => {},
    });

    // Wire the extracted services to this component's form (F-ARCH-11). The
    // services own the debounced pipelines; the component supplies the form
    // snapshot (estimate) and the persistence dispatch + suppression latch
    // mirror (autosave). Kept form-agnostic so the services hold no form ref.
    this.vramEstimation.configure(() => {
      const defId = this.form.get('definition_id')?.value;
      if (!defId) return null;
      return { defId, config: this.form.getRawValue() };
    });
    this.templateAutosave.configure({
      dispatch: (value, defId) => {
        if (this.templateSelector) {
          this.templateSelector.triggerAutoSave(value, defId);
        }
      },
      // Read the selector's auto-save latch (read-only here) so a save scheduled
      // while an apply holds it is dropped at dispatch time.
      suppressed: () => this.templateSelector?.autoSaveLatch.held() ?? false,
    });

    effect(() => {
      const schema = this.schema();
      // Explicit reactive triggers: rebuild the form only when the schema
      // changes (e.g. scope switch reloads it) or the model list first arrives.
      const models = this.availableModels();
      if (!schema) return;

      // The rebuild mutates many of this component's signals (`properties`,
      // `groups`, `modelSelectionProps`, …) — each a fresh array/object every
      // run. Running it tracked would make this effect depend on its own
      // writes and re-fire forever (the scope-switch freeze). `untracked`
      // confines the writes so the effect re-runs ONLY on schema/models change.
      untracked(() => {
        this.buildForm();

        // Ensure definition_id is initialized if form is empty
        const currentDef = this.form.get('definition_id')?.value;
        const model = models.find(m => m.id === currentDef);

        if (model) {
          this.selectedFamily.set(model.family ?? '');
        } else if (models.length > 0) {
          const firstModel = models[0];
          this.selectedFamily.set(firstModel.family ?? '');
          this.form.get('definition_id')?.setValue(firstModel.id);
        }

        // Trigger initial VRAM estimate
        this.vramEstimation.schedule();

        // Dispose the previous rebuild's form subscriptions before wiring up
        // new ones — see the `_formValueSubs` field comment. `takeUntilDestroyed`
        // still backstops component destroy; this explicit unsubscribe is what
        // stops each rebuild from stacking another live pair.
        this._formValueSubs?.unsubscribe();
        this._formValueSubs = new Subscription();

        // Re-estimate on any config field change (definition, quantization,
        // LoRA rank, etc.). The 800ms debounce here + the service's own 800ms
        // trigger debounce reproduce the original two-stage pipeline.
        this._formValueSubs.add(
          this.form.valueChanges.pipe(
            debounceTime(800),
            takeUntilDestroyed(this.destroyRef),
          ).subscribe(() => this.vramEstimation.schedule())
        );

        // Auto-save: persist changes to the active template on every form
        // change (debounced + suppression-gated inside TemplateAutosaveService).
        this._formValueSubs.add(
          this.form.valueChanges.pipe(
            takeUntilDestroyed(this.destroyRef),
          ).subscribe((newVal) => {
            // A reset is not an edit: its own writes never persist.
            if (this._resetting) return;
            const defId = this.form.get('definition_id')?.value;
            if (defId) {
              this.templateAutosave.schedule(newVal, defId);
            }
          })
        );
      });
    });
  }

  /**
   * Fetch the capability descriptor for a definition and store it in the
   * `capabilities` signal. On any failure (or empty id) the signal is cleared
   * to null => every field stays visible (fail-open, never crash).
   * Read-only/additive: does not mutate the form or interfere with the
   * model-change-modal / targeted-layers reset flow.
   */
  private _loadFieldCapabilities(definitionId: string): void {
    // Only the latest request may land: an answer for a definition the user has since switched
    // away from would set its descriptor and re-seed its defaults over the current one's.
    const request = ++this._capabilitiesRequest;
    if (!definitionId) {
      this.capabilities.set(null);
      this._capabilitiesAnswered = request;
      this._capabilitiesAnsweredFor = '';
      return;
    }
    // Snapshot the seeding block at INVOCATION time. The capabilities fetch may
    // resolve asynchronously (HTTP) and outlive the 1500ms window in which a
    // template with values blocks seeding. Capturing here ensures a definition
    // change driven by such a template never clobbers the template's values even
    // if the HTTP response lands after the block has been released, unless a
    // reset (the Default template, a rebuild) handed the form back since.
    // The block this request was made under, named by the reset count (-1: none).
    const blockedUnder = this._seedingBlocked ? this._resets : -1;
    this.modelCapabilitiesService.getCapabilities(definitionId).subscribe({
      next: (caps) => {
        if (request !== this._capabilitiesRequest) return; // superseded by a later selection
        this.capabilities.set(caps);
        this._capabilitiesAnswered = request;
        this._capabilitiesAnsweredFor = definitionId;
        // Fill pristine controls from the definition's per-definition defaults.
        // Skipped when this load was triggered as part of applying a template
        // (the template's values must win), unless the form was reset since.
        const blocked = blockedUnder === this._resets;
        if (!blocked && caps?.defaults) {
          this.applyDefinitionDefaults(caps.defaults);
        }
        this.syncDistillationControls();
      },
      error: () => {
        if (request !== this._capabilitiesRequest) return;
        this.capabilities.set(null);
        this._capabilitiesAnswered = request;
        this._capabilitiesAnsweredFor = definitionId;
      },
    });
  }

  /** Counts `_loadFieldCapabilities` calls; a response whose number is not the latest is dropped. */
  private _capabilitiesRequest = 0;

  /** The request number whose answer `capabilities` holds; behind `_capabilitiesRequest` while one is in flight. */
  private _capabilitiesAnswered = 0;

  /** The definition the answer in `capabilities` is for. The request counters move only once the
   *  capabilities effect runs, so a selection made in the same tick shows here first. */
  private _capabilitiesAnsweredFor = '';

  /** True only while a template or job that carries values is applying: its values win over seeding.
   *  The Default template carries none and never sets it. Cleared by `_handBackToSeeding()`. */
  private _seedingBlocked = false;

  /** Counts `_handBackToSeeding()` calls: an answer requested under a block seeds after a reset. */
  private _resets = 0;

  /**
   * Resolve the schema (JSON-Schema) default for a top-level form key, or
   * `undefined` if the key/schema is unknown. Used to decide whether a control
   * still holds its schema default (safe to overwrite with a definition default)
   * vs. a value the user/template set (must be preserved).
   */
  private _schemaDefaultFor(key: string): unknown {
    const props = this.schema()?.properties;
    if (!props || !props[key]) return undefined;
    return this.resolveSchema(props[key])?.default;
  }

  /**
   * Apply per-definition `defaults` to the form WITHOUT overriding template or
   * user values. Precedence (highest→lowest): user edits / applied template >
   * definition defaults > schema defaults.
   *
   * A control is patched ONLY when ALL of:
   *  (a) no template or job that carries values is applying (`_seedingBlocked`:
   *      its values win — early return guards the entire operation);
   *  (b) the key maps to a real, non-group form control (backend key); a list
   *      control is seeded only when it is a list of primitives
   *      (`_seedPrimitiveArray`), never an object list such as `datasets`;
   *  (c) the control is pristine (`!control.dirty`), no template or job restored
   *      it (`_restoredKeys`), AND either this seeding still owns it (it holds
   *      the value a previous seeding wrote, `_seededDefaults`) or its current
   *      value still equals the field's schema default — or, when no schema
   *      default exists, the current value is empty (null / undefined / '').
   *      This conservative rule errs toward NOT overwriting: any value that
   *      differs (a template value, a user edit, another writer) is left untouched.
   *
   * On a definition switch, a control this seeding still owns that the new
   * `defaults` do not name goes back to its schema default: a value the
   * previous definition seeded is never left behind as if someone chose it.
   *
   * Patches use `{ emitEvent: false }` and never mark controls dirty (defaults
   * are not user edits). The whole batch runs under the child's auto-save
   * latch (`autoSaveLatch`) so it cannot spawn a phantom auto-saved template,
   * and the VRAM estimate is refreshed once afterward via the debounced subject.
   */
  applyDefinitionDefaults(defaults: Record<string, unknown>): void {
    // (a) A template or job with values owns the form right now — its values win.
    if (this._seedingBlocked) return;
    if (!defaults) return;

    // Suppress auto-save so filling defaults doesn't create/overwrite a template. When an apply
    // already holds the latch it stays that apply's to release; claiming it here would supersede
    // that apply's token and open the latch under it at the end of this batch.
    const latch = this.templateSelector?.autoSaveLatch;
    const autoSaveToken = latch && !latch.held() ? latch.claim() : null;

    let patchedAny = false;
    try {
      // The new defaults' keys, then every key a previous seeding still holds (it goes back to the
      // schema default when the new definition names none).
      const keys = new Set([...Object.keys(defaults), ...this._seededDefaults.keys()]);
      for (const key of keys) {
        const named = Object.prototype.hasOwnProperty.call(defaults, key);
        // (b) Must be a real backend control. A list of primitives is seeded by
        // its own rule; object lists and groups are out of scope for defaults.
        const control = this.form.get(key);
        if (control instanceof FormArray) {
          if (this._seedPrimitiveArray(key, control, named ? defaults[key] : undefined)) patchedAny = true;
          continue;
        }
        if (!control || control instanceof FormGroup) {
          this._seededDefaults.delete(key);
          continue;
        }

        // (c) A restored or edited control, or one another writer changed, is not the seed's.
        const owned = this._ownsSeed(key, control);
        if (this._restoredKeys.has(key) || control.dirty) continue;
        const schemaDefault = this._schemaDefaultFor(key);
        const current = control.value;
        const stillSchemaDefault =
          schemaDefault !== undefined
            ? current === schemaDefault
            : current === null || current === undefined || current === '';
        if (!owned && !stillSchemaDefault) continue;

        if (!named) {
          // A seed the new definition does not name: back to the schema default.
          this._seededDefaults.delete(key);
          const fallback = schemaDefault !== undefined ? schemaDefault : null;
          if (current !== fallback) {
            control.setValue(fallback, { emitEvent: false });
            patchedAny = true;
          }
          continue;
        }

        const next = defaults[key];
        this._seededDefaults.set(key, next);
        if (next === current) continue; // nothing to change

        control.setValue(next, { emitEvent: false });
        // The model's guidance target is a seeded value, not a template's: it still follows
        // the handling (`_seedGuidanceScale`).
        if (key === 'distillation_guidance_scale' && typeof next === 'number') this._seededGuidanceScale = next;
        if (key === 'distillation_guidance_schedule' && typeof next === 'string') this._seededGuidanceSchedule = next;
        patchedAny = true;
      }
      if (this._seedSamplePromptRows(defaults)) patchedAny = true;
    } finally {
      autoSaveToken?.release();
    }

    // Refresh the VRAM estimate / preview once, without re-enabling auto-save
    // (the estimate pipeline only refreshes the estimate, never saves).
    if (patchedAny) {
      // The writes above emit nothing, so a re-seeded parent (a switch from `uniform` back to
      // `logit_normal`) would leave its gated controls disabled, and out of the submitted value.
      this._updateDisabledStates?.();
      this._updateLoraNamePreview();
      this.vramEstimation.schedule();
    }
  }

  /** Top-level keys automatic seeding wrote, with the value it wrote (provenance, LANE-193). A key
   *  stays owned only while its control is pristine and still holds that value: a user edit (dirty),
   *  a template/job restore (`_restoredKeys`) or any other writer (a different value) disowns it. */
  private _seededDefaults = new Map<string, unknown>();

  /** Top-level keys a template or job restore wrote (`patchFormRecursive` on the form). Seeding
   *  never touches them, first seeding included and even when the restored value equals the schema
   *  default, until the Default template's reset or a form rebuild hands them back (`_handBackToSeeding`). */
  private _restoredKeys = new Set<string>();

  private static _sameValue(a: unknown, b: unknown): boolean {
    if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((v, i) => v === b[i]);
    return a === b;
  }

  /** Whether automatic seeding still owns `key`; a key it no longer owns leaves the record. */
  private _ownsSeed(key: string, control: AbstractControl): boolean {
    if (!this._seededDefaults.has(key)) return false;
    const owned = !control.dirty && !this._restoredKeys.has(key)
      && TrainingDynamicConfigComponent._sameValue(control.value, this._seededDefaults.get(key));
    if (!owned) this._seededDefaults.delete(key);
    return owned;
  }

  /**
   * The one place provenance is handed back: every control is the seeding's again, with no seeded
   * or restored record and nothing marked edited (arrays and the form itself included). Called
   * only at the end of `resetFormToDefaults()` and by `buildForm()`, so a caller cannot reset the
   * values and keep the marker. `markAsPristine` emits no `valueChanges`.
   */
  private _handBackToSeeding(): void {
    this._seededDefaults.clear();
    this._restoredKeys.clear();
    this._seedingBlocked = false;
    this._resets++;
    this.form.markAsPristine();
  }

  /** True while `resetFormToDefaults()` writes: the auto-save pipeline schedules nothing from it. */
  private _resetting = false;

  /**
   * Seed a list-of-primitives control (e.g. `fixed_sigmas`) from a definition default, by the
   * same rule as a scalar: only a pristine, unrestored list that a previous seeding still owns or
   * that still holds its schema default (an absent or null schema default counts as the empty
   * list) is replaced, and only by a list of primitives. `next` undefined means the definition
   * names no list: an owned list goes back to the schema default. Object lists (`datasets`,
   * `sample_prompts`) and a non-list value are ignored. The rows are swapped without events and
   * without marking anything dirty.
   */
  private _seedPrimitiveArray(key: string, control: FormArray, next: unknown): boolean {
    if (!this.isPrimitiveArray(key)) {
      this._seededDefaults.delete(key);
      return false;
    }
    if (next !== undefined && (!Array.isArray(next) || next.some((v) => v !== null && typeof v === 'object'))) {
      return false;
    }
    const owned = this._ownsSeed(key, control);
    if (control.dirty || this._restoredKeys.has(key)) return false;
    const schemaDefault = this._schemaDefaultFor(key);
    const baseline = Array.isArray(schemaDefault) ? schemaDefault : [];
    const current = control.value as unknown[];
    const sameList = TrainingDynamicConfigComponent._sameValue;
    if (!owned && !sameList(current, baseline)) return false;

    let target: unknown[];
    if (next === undefined) {
      if (!owned) return false;
      this._seededDefaults.delete(key);
      target = baseline;
    } else {
      target = next as unknown[];
      this._seededDefaults.set(key, [...target]);
    }
    if (sameList(current, target)) return false;

    control.clear({ emitEvent: false });
    for (const value of target) control.push(new FormControl(value), { emitEvent: false });
    return true;
  }

  /** The sample-prompt fields a definition's `defaults` seed (field -> defaults key). */
  private static readonly SAMPLE_SEED_KEYS: Record<string, string> = {
    num_inference_steps: 'num_inference_steps',
    guidance_scale: 'guidance_scale',
    width: 'resolution',
    height: 'resolution',
  };

  /** The sample-prompt row controls whose value automatic seeding put there (provenance, not value
   *  equality): a definition change re-seeds only these and unset controls. A template/job patch
   *  (patchFormRecursive) disowns every control it writes, and a typed value is `dirty`, so a value
   *  that merely EQUALS the previous seed is never mistaken for one (LANE-165 verify 5 finding 1.01). */
  private _seedOwned = new WeakSet<AbstractControl>();

  /** The fixed sample-prompt row values every definition that has NOT opted in keeps. */
  private static readonly SAMPLE_FIXED_SEEDS: Record<string, number> = {
    num_inference_steps: 20,
    guidance_scale: 3.5,
    width: 1024,
    height: 1024,
  };

  /**
   * The seed for one sample-prompt field: the selected definition's own default when it opted in
   * (`capabilities.seed_prompt_defaults`, from architecture_params `sampling.seed_prompt_defaults`),
   * otherwise the fixed 20 / 3.5 / 1024.
   */
  private _sampleSeedFor(field: string, defaults: Record<string, unknown> | null | undefined): unknown {
    if (this.capabilities()?.capabilities?.seed_prompt_defaults === true) {
      const key = TrainingDynamicConfigComponent.SAMPLE_SEED_KEYS[field];
      const value = key ? defaults?.[key] : undefined;
      return typeof value === 'number' ? value : undefined;
    }
    return TrainingDynamicConfigComponent.SAMPLE_FIXED_SEEDS[field];
  }

  /**
   * Seed the sample-prompt rows' steps / guidance / size from the selected definition's defaults, so
   * the form shows (and sends) the value the sampler will execute. Only a row control that is unset
   * (null / '') or still owned by automatic seeding (`_seedOwned`) is patched; a typed or
   * template/job-restored value is never touched.
   */
  private _seedSamplePromptRows(defaults: Record<string, unknown>): boolean {
    const rows = this.form.get('sample_prompts');
    if (!(rows instanceof FormArray)) return false;
    let patched = false;
    for (const field of Object.keys(TrainingDynamicConfigComponent.SAMPLE_SEED_KEYS)) {
      const next = this._sampleSeedFor(field, defaults);
      if (next === undefined) continue;
      for (const row of rows.controls) {
        const control = row.get(field);
        if (!control) continue;
        if (control.dirty) {
          this._seedOwned.delete(control);
          continue;
        }
        const cur = control.value;
        const unset = cur === null || cur === undefined || cur === '';
        if (!unset && !this._seedOwned.has(control)) continue;
        if (cur !== next) {
          control.setValue(next, { emitEvent: false });
          patched = true;
        }
        this._seedOwned.add(control);
      }
    }
    return patched;
  }

  /** A template/job value now sits in every control `value` reaches: automatic seeding no longer
   *  owns them (a row the patch grew was seeded by addArrayItem and is disowned here too). */
  private _disownSeeded(control: AbstractControl, value: unknown): void {
    if (control instanceof FormArray) {
      if (!Array.isArray(value)) return;
      value.forEach((v, i) => {
        const child = control.at(i);
        if (child) this._disownSeeded(child, v);
      });
    } else if (control instanceof FormGroup) {
      if (value === null || typeof value !== 'object') return;
      for (const k of Object.keys(value as Record<string, unknown>)) {
        const child = control.get(k);
        if (child) this._disownSeeded(child, (value as Record<string, unknown>)[k]);
      }
    } else {
      this._seedOwned.delete(control);
    }
  }

  onFamilyChange(event: Event) {
    const family = (event.target as HTMLSelectElement).value;
    this.selectedFamily.set(family);
    // Auto-select first definition in family
    const defs = this.filteredDefinitions();
    if (defs.length > 0) {
      this.form.get('definition_id')?.setValue(defs[0].id);
    }
    this.vramEstimation.schedule();
  }

  // --- VRAM Estimation ---
  // The debounced estimate pipeline + request building + signals now live in
  // VramEstimationService (F-ARCH-11). The component only schedules refreshes.

  /** Force a re-estimate (e.g. after the shell backfills calibration stats). */
  refreshEstimate(): void {
    this.vramEstimation.schedule();
  }

  // --- Config Help System ---

  hasHelp(key: string): boolean {
    return !!this.configHelp()[key];
  }

  getHelpTip(key: string): string {
    return this.configHelp()[key]?.tip || '';
  }

  getHelpTitle(key: string): string {
    const schema = this.schema();
    if (schema?.properties?.[key]?.title) {
      return schema.properties[key].title;
    }
    // Cards that own a whole sub-config namespace their help keys
    // (`adaptive_targeting.interval_steps`); title from the leaf segment so the
    // modal reads "Interval Steps", not "Adaptive Targeting.interval Steps".
    const leaf = key.includes('.') ? key.slice(key.lastIndexOf('.') + 1) : key;
    return leaf.replace(/_/g, ' ').replace(/\b\w/g, (c: string) => c.toUpperCase());
  }

  /** Resolve the help data for `key` and open the registered config-help modal. */
  openHelpModal(key: string): void {
    this.overlay.openModal('config-help', {
      title: this.getHelpTitle(key),
      tip: this.getHelpTip(key),
      detailHtml: this.renderHelpDetail(key),
    });
  }

  /** Open the registered model-source config modal for the current definition. */
  openSourceConfigModal(): void {
    const defId = this.currentDefinitionId();
    if (!defId) return;
    this.overlay.openModal('model-source-config', {
      definitionId: defId,
      definitionName: this.selectedDefinition()?.name || '',
      initialBrowsePath: this.defaultModelPath(),
      onSaved: (override: ModelSourceOverride | null) => this.onSourceOverrideSaved(override),
    });
  }

  // --- Model Change → Target Layers Modal ---

  onModelChangeKeep(): void {
    // Revert model family and definition silently (emitEvent: false)
    // to bypass the depends_on cascade and prevent re-triggering the modal
    if (this._previousModelFamily != null) {
      this.form.get('model_family')?.setValue(this._previousModelFamily, { emitEvent: false });
      this.selectedFamily.set(this._previousModelFamily);
      this._lastKnownModelFamily = this._previousModelFamily;
    }
    if (this._previousDefinitionId != null) {
      this.form.get('definition_id')?.setValue(this._previousDefinitionId, { emitEvent: false });
      this.currentDefinitionId.set(this._previousDefinitionId);
      this._lastKnownDefinitionId = this._previousDefinitionId;
    }
    this._pendingDefinitionId = null;
    this._previousModelFamily = null;
    this._previousDefinitionId = null;
  }

  onModelChangeReset(): void {
    const ctrl = this.form.get('targeted_layers') as FormControl<string[]>;
    if (ctrl) {
      ctrl.setValue([]);
    }
    // Sync signals to the actual form values (depends_on used emitEvent:false,
    // so the signals are still pointing to the OLD model)
    const newFamily = this.form.get('model_family')?.value || '';
    const newDefId = this.form.get('definition_id')?.value || '';
    this.selectedFamily.set(newFamily);
    // Setting currentDefinitionId drives `_capabilitiesEffect`, which refreshes
    // the field-visibility descriptor for the newly-applied model.
    this.currentDefinitionId.set(newDefId);
    this._lastKnownModelFamily = newFamily;
    this._lastKnownDefinitionId = newDefId;
    // Trigger capabilities reload for advanced VRAM card
    if (newDefId && this.advancedVramCard) {
      this.advancedVramCard.loadCapabilities(newDefId);
    }
    this._pendingDefinitionId = null;
    this._previousModelFamily = null;
    this._previousDefinitionId = null;
  }

  private _checkTargetLayersOnModelChange(prevFamily: string, prevDefId: string): void {
    const ctrl = this.form.get('targeted_layers') as FormControl<string[]>;
    if (ctrl && ctrl.value?.length > 0) {
      // Snapshot the previous model so "Keep" can revert
      this._previousModelFamily = prevFamily;
      this._previousDefinitionId = prevDefId;
      // Ask via the generic confirm modal: confirm = switch & reset layers,
      // cancel = keep the previous model + layers.
      this.overlay.openModal('confirm', {
        title: 'Model Changed',
        message:
          'You have targeted layers selected for the previous model. The targeted ' +
          'layer selection is not compatible with the new model. Keep your current ' +
          'model and layers, or switch models and reset the layer selection?',
        cancelLabel: 'Keep Model & Layers',
        confirmLabel: 'Switch & Reset',
        onConfirm: () => this.onModelChangeReset(),
        onCancel: () => this.onModelChangeKeep(),
      });
    }
  }

  renderHelpDetail(key: string): string {
    const raw = this.configHelp()[key]?.detail || '';
    return raw
      .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
      .replace(/`(.*?)`/g, '<code>$1</code>')
      .replace(/^- (.+)$/gm, '<li>$1</li>')
      .replace(/(<li>[\s\S]*?<\/li>)/g, '<ul>$1</ul>')
      .replace(/\n\n/g, '</p><p>')
      .replace(/\n/g, '<br>');
  }

  // --- Template Logic ---

  onTemplateApplied(event: { config: TrainingConfig, isDefault: boolean, definitionId?: string, auto?: boolean }) {
    // The selector fires a one-time `auto` apply on load so the estimate wall
    // reflects the active template. A Jobs-screen handoff (Reload / Save
    // template) takes precedence — if one already landed, ignore the auto apply
    // so it can't clobber the handed-off config (either ordering is safe: a
    // handoff after this still wins, as it isn't gated). The selector latched its
    // auto-save suppression before emitting, so the yielding apply still releases it.
    if (event.auto && this._externalConfigApplied) {
      // Takes over what is held (the guard only if a handoff still holds it) and
      // releases it on this apply's timer.
      this._claimApplyGuard(this._isTemplateApplying).releaseLater();
      return;
    }
    const claim = this._claimApplyGuard();
    try {
      if (event.isDefault) {
        // The reset itself hands every control back to the seeding (`_handBackToSeeding`).
        this.resetFormToDefaults();
        this._reapplyModelDefaults();
        // The reset drops the knob dict back to `{}`; the card re-materializes
        // it so the control never holds a partial config.
        this.adaptiveCard?.refreshFromControl();
      } else {
        this._seedingBlocked = true;
        if (event.definitionId) {
          const model = this.availableModels().find(m => m.id === event.definitionId);
          if (model) {
            this.selectedFamily.set(model.family ?? '');
            // Explicitly update the form control so valueChanges triggers the tracking signal
            this.form.get('definition_id')?.setValue(event.definitionId);
          }
        }
        this.patchFormRecursive(this.form, event.config);
        // Sync block swap slider values from loaded template
        this._syncBlockSwapFromForm();
        // Rebuild target layers tree from the newly-patched control
        this.targetLayersCard?.refreshFromControl();
        // Re-normalize the adaptive knob dict from the freshly-patched control.
        this.adaptiveCard?.refreshFromControl();
      }
    } finally {
      // ALWAYS release the child's auto-save suppression, even if the
      // reset/patch above throws — a latched suppression silently
      // disables every future auto-save (no template would ever be created).
      claim.releaseLater();
    }
  }

  /**
   * Opens the guard for a Jobs-screen handoff that carries values (reload, save template):
   * the template guard, the seeding block and the selector's auto-save suppression, released
   * together through the returned claim.
   */
  private _beginExternalApply(): { releaseLater(): void } {
    this._externalConfigApplied = true;
    const claim = this._claimApplyGuard();
    this._seedingBlocked = true;
    return claim;
  }

  /** Held while a template or job applies (the template guard); `_isTemplateApplying` reads it. */
  private readonly _applyGuard = new OwnedLatch();

  /** True while a template or job apply holds the guard (only a claim's token opens it): the
   *  model-change effects (target layers modal, family switch) stand aside. Seeding is gated
   *  separately by `_seedingBlocked`. */
  private get _isTemplateApplying(): boolean {
    return this._applyGuard.held();
  }

  /**
   * Claims the template guard (unless `guard` is false) and the selector's auto-save latch for
   * one apply. `releaseLater()` is the one release: 1.5 s later (once its debounced
   * valueChanges settle) it opens both, and ends the seeding block, but only if no later apply
   * claimed them since; a later claim supersedes this one's tokens, so an earlier apply's timer
   * (or throw path) can never open them under a later apply.
   */
  private _claimApplyGuard(guard = true): { releaseLater(): void } {
    const guardToken = guard ? this._applyGuard.claim() : null;
    const autoSaveToken = this.templateSelector?.autoSaveLatch.claim();
    return {
      releaseLater: () => {
        setTimeout(() => {
          if (guardToken?.release()) this._seedingBlocked = false;
          autoSaveToken?.release();
        }, 1500);
      },
    };
  }

  /**
   * "Default" means the current model's default settings, so after the schema reset the
   * model's own defaults (`capabilities().defaults`) go back in, and the distillation
   * controls are made valid again. The selector applies Default by itself on load, often
   * just after those defaults landed; without this the reset wiped them on first load.
   * Only an answer for the request still current, and for the definition now selected, is
   * used: while the selected model's answer is in flight (or not yet asked for, when the
   * selection changed in this same tick), `capabilities()` still holds the previous model's,
   * and the selected model's `next` handler seeds (and syncs the distillation controls) when
   * it lands.
   */
  private _reapplyModelDefaults(): void {
    if (this._capabilitiesAnswered !== this._capabilitiesRequest) return;
    if (this._capabilitiesAnsweredFor !== (this.form.get('definition_id')?.value || '')) return;
    const defaults = this.capabilities()?.defaults;
    if (defaults) this.applyDefinitionDefaults(defaults);
    this.syncDistillationControls();
  }

  /**
   * Every control back to its schema default, and handed back to the seeding: nothing is left
   * edited, restored or seed-owned when it returns (`_handBackToSeeding`). Its own writes never
   * schedule an auto-save.
   */
  resetFormToDefaults() {
    this._resetting = true;
    try {
      this._resetValuesToSchemaDefaults();
      this._handBackToSeeding();
    } finally {
      this._resetting = false;
    }
  }

  private _resetValuesToSchemaDefaults(): void {
    const schema = this.schema();
    const props = schema?.properties || {};

    Object.keys(this.form.controls).forEach(key => {
      // Default = "default settings for the CURRENT model": the virtual
      // Default selector entry carries the current definition id, so the
      // model selection must survive the reset. Resetting model_family to
      // its schema default silently switched the family, which reloads the
      // schema and rebuilds the whole form mid-flight.
      if (key === 'definition_id' || key === 'model_family') return;

      const propSchema = this.resolveSchema(props[key]);
      const control = this.form.get(key);

      if (propSchema.type === 'array') {
        // Schema-`array` props are not always FormArrays: layer_checklist
        // (targeted_layers) is built as a flat FormControl<string[]> (see
        // buildForm). Calling .clear() on it threw mid-loop, aborting the
        // reset AND leaking the selector's held auto-save latch forever.
        if (!(control instanceof FormArray)) {
          control?.setValue(propSchema.default ?? []);
          return;
        }
        const formArray = control;
        formArray.clear();
        const defaults = Array.isArray(propSchema.default) ? propSchema.default : [];
        defaults.forEach(() => {
          this.addArrayItem(key, propSchema.items);
        });
        if (this.isPrimitiveArray(key)) {
          formArray.patchValue(defaults);
        } else {
          // Object arrays with a minimum row count (`datasets`, minItems: 1)
          // are seeded back to that minimum with blank rows — mirroring
          // buildForm()'s initial auto-add. The schema declares no default for
          // them, so a bare clear left ZERO rows and the Datasets card
          // collapsed to "No items added" on the next change-detection pass.
          const minRows = propSchema.minItems ?? (key === 'datasets' ? 1 : 0);
          while (formArray.length < minRows) {
            this.addArrayItem(key, propSchema.items);
          }
        }
      } else if (propSchema.type === 'object' && control instanceof FormControl) {
        // Object-valued fields render through their own card and are built as
        // plain FormControls holding a DICT (block_swap_sliders,
        // adaptive_targeting). The scalar `''` fallback below would put a
        // string where the submitted payload must carry an object.
        control.setValue(propSchema.default ?? {});
      } else {
        const def = propSchema.default !== undefined ? propSchema.default : '';
        control?.setValue(def);
      }
    });
  }

  patchFormRecursive(formGroup: FormGroup | FormArray, config: any) {
    Object.keys(config).forEach(key => {
      const control = formGroup.get(key);
      if (!control) return;

      const value = config[key];
      if (formGroup === this.form) {
        // A template's or job's value: automatic seeding never takes this control back until the
        // Default template's reset (`_restoredKeys`).
        this._restoredKeys.add(key);
        this._seededDefaults.delete(key);
      }

      if (control instanceof FormArray) {
        while (control.length !== value.length) {
          if (control.length < value.length) {
            const schema = this.getSchemaForKey(key, formGroup);
            if (schema && schema.items) {
              this.addArrayItem(key, schema.items);
            } else if (control.length > 0) {
              // Schema lookup can return null mid-load (properties() not yet
              // populated). Clone an existing row's control structure rather
              // than `return`-ing, which would SKIP this key and leave the
              // array at its pre-seeded default (the bug where a saved
              // `datasets` selection reverted to the first dataset on reload).
              control.push(this.cloneArrayRow(control.at(0)));
            } else {
              // Empty array AND no resolvable schema (worst-case mid-load). For
              // a PRIMITIVE array (e.g. `resolutions`) we can still grow it with
              // plain controls seeded from the target values, so the saved list
              // loads instead of collapsing to its first element ("only 1024
              // selected"). Object rows need a structure we can't synthesise
              // without a schema or an existing row, so those stop here.
              const sample = Array.isArray(value) ? value[control.length] : undefined;
              if (sample !== null && typeof sample === 'object') break;
              control.push(new FormControl(sample ?? null));
            }
          } else {
            control.removeAt(control.length - 1);
          }
        }
        control.patchValue(value);
        this._disownSeeded(control, value);

      } else if (control instanceof FormGroup) {
        this.patchFormRecursive(control, value);
      } else {
        control.setValue(value);
        this._seedOwned.delete(control);
      }
    });
  }

  /** Build a new array row mirroring an existing row's control structure (keys
   *  + nesting), seeded with that row's current values. Used as a fallback when
   *  growing a FormArray during a patch and the item schema isn't resolvable
   *  yet — `patchValue` then overwrites the seeded values with the real config. */
  private cloneArrayRow(template: AbstractControl): AbstractControl {
    if (template instanceof FormGroup) {
      const group: Record<string, AbstractControl> = {};
      for (const k of Object.keys(template.controls)) {
        group[k] = this.cloneArrayRow(template.get(k)!);
      }
      return this.fb.group(group);
    }
    if (template instanceof FormArray) {
      return this.fb.array(template.controls.map(c => this.cloneArrayRow(c)));
    }
    return new FormControl(template.value);
  }

  getControl(key: string): FormControl {
    return this.form.get(key) as FormControl;
  }

  getArrayStringControl(key: string): FormControl<string[]> {
    return this.form.get(key) as FormControl<string[]>;
  }

  /** Object-valued fields (block_swap_sliders, adaptive_targeting) are built as
   *  plain FormControls holding a dict — see buildForm. */
  getObjectControl(key: string): FormControl<Record<string, unknown>> {
    return this.form.get(key) as FormControl<Record<string, unknown>>;
  }

  /** Live state of the `adaptive_targeting` toggle that gates the adaptive card. */
  isAdaptiveTargetingOn(): boolean {
    return isTruthyFlag(this.form.get('adaptive_targeting')?.value);
  }

  getSchemaForKey(key: string, parent?: unknown): SchemaNode | null {
    const prop = this.properties().find(p => p.key === key);
    if (prop) return prop.schema;
    return null;
  }

  // --- External Config Import (from Job Queue) ---

  importTemplate(name: string, config: TrainingConfig, definitionId: string) {
    this._externalConfigApplied = true;
    if (this.templateSelector) {
      this.templateSelector.importExternalTemplate(name, config, definitionId);
    }

    // Switch family to match the template's definition
    const model = this.availableModels().find(m => m.id === definitionId);
    if (model) {
      this.selectedFamily.set(model.family ?? '');
    }
    this.patchFormRecursive(this.form, config);
  }

  /**
   * Edit an EXISTING template in place (Projects "Edit" → Training, Bug A) or
   * reload a job onto its source template (Bug B). Unlike importTemplate, this
   * never clones a copy: the selector adopts `templateId` as the save-target
   * (recreating it only if it was deleted), and the form is patched with the
   * handed-off `config` (the job's actual run values for a reload). Mirrors
   * loadExternalConfig's auto-save suppression so the patch itself doesn't
   * immediately rewrite the template.
   */
  applyExistingTemplate(templateId: string, name: string, config: TrainingConfig, definitionId: string) {
    const claim = this._beginExternalApply();
    try {
      this.templateSelector?.adoptExternalTemplate(templateId, name, config, definitionId);

      const resumePath = this.form.get('resume_from_checkpoint')?.value;

      const model = this.availableModels().find(m => m.id === definitionId);
      if (model) {
        this.selectedFamily.set(model.family ?? '');
      }
      this.patchFormRecursive(this.form, config);

      if (resumePath) {
        this.form.get('resume_from_checkpoint')?.setValue(resumePath);
      }

      this._syncBlockSwapFromForm();
      this.targetLayersCard?.refreshFromControl();
      // Re-normalize the adaptive knob dict from the freshly-patched control.
      this.adaptiveCard?.refreshFromControl();
    } finally {
      // ALWAYS arm the one release, even if the patch throws: a latched
      // suppression would silently drop every later auto-save.
      claim.releaseLater();
    }
  }

  loadExternalConfig(config: TrainingConfig) {
    // Suppress auto-save so patching the form doesn't create a new template
    const claim = this._beginExternalApply();
    try {
      // Preserve session-specific fields that should not be overwritten by templates
      const resumePath = this.form.get('resume_from_checkpoint')?.value;

      // Switch family + definition to match the config being loaded
      const defId = config['definition_id'];
      if (defId) {
        const model = this.availableModels().find(m => m.id === defId);
        if (model) {
          this.selectedFamily.set(model.family ?? '');
        }
      }
      this.patchFormRecursive(this.form, config);

      // Restore session-specific fields
      if (resumePath) {
        this.form.get('resume_from_checkpoint')?.setValue(resumePath);
      }

      // Sync block swap slider values from loaded config
      this._syncBlockSwapFromForm();
      // Rebuild target layers tree from the newly-patched control
      this.targetLayersCard?.refreshFromControl();
      // Re-normalize the adaptive knob dict from the freshly-patched control.
      this.adaptiveCard?.refreshFromControl();
    } finally {
      // Release auto-save suppression after debounced valueChanges settle, even if the patch throws.
      claim.releaseLater();
    }
  }
  buildForm() {
    const schema = this.schema();
    const props = schema?.properties || {};
    const group: any = {};
    const properties: SchemaProp[] = [];
    const nestedItemPropsMap: Record<string, SchemaProp[]> = {};

    for (const key in props) {
      if (props.hasOwnProperty(key)) {
        const propSchema = this.resolveSchema(props[key]);
        properties.push({ key, schema: propSchema });

        if (propSchema.type === 'array') {
          if (propSchema.ui_type === 'layer_checklist') {
            // we want a flat FormControl<string[]> instead of a dynamic FormArray of FormControls
            group[key] = new FormControl(propSchema.default || []);
          } else {
            const array = this.fb.array([]);
            group[key] = array;

            if (this.isPrimitiveArrayForKey(key, properties)) {
              const defaults = Array.isArray(propSchema.default) ? propSchema.default : [];
              defaults.forEach((d) => {
                array.push(new FormControl(d));
              });
            } else {
              nestedItemPropsMap[key] = this.getArrayItemProps(propSchema.items);
            }
          }
        } else if (propSchema.type === 'object') {
          // block_swap_sliders / adaptive_targeting use a plain FormControl so
          // setValue() works with the whole dict (dynamic keys, no sub-controls)
          if (propSchema.ui_type === 'block_swap_sliders' || propSchema.ui_type === 'adaptive_targeting') {
            group[key] = new FormControl(propSchema.default ?? {});
          } else {
            group[key] = this.fb.group({}); // Simple placeholder
          }
        } else {
          const validators = [];
          if (schema?.required?.includes(key)) {
            validators.push(Validators.required);
          }
          const defaultValue = propSchema.default !== undefined ? propSchema.default : '';
          group[key] = new FormControl(defaultValue, validators);
        }
      }
    }
    this.form = this.fb.group(group);
    // Every provenance record names a control of the form it was made on: a rebuilt form has none.
    this._handBackToSeeding();
    this.properties.set(properties);
    this.nestedItemPropsMap.set(nestedItemPropsMap);

    // Group properties for categorization in UI
    this.organizeGroups(properties);

    // Auto-add first dataset if none exist
    if (group['datasets'] && this.getFormArray('datasets').length === 0) {
      const datasetsSchema = props['datasets'];
      if (datasetsSchema && datasetsSchema.items) {
        this.addArrayItem('datasets', datasetsSchema.items);
      }
    }

    // Auto-set LR defaults when optimizer changes
    this.form.get('optimizer_type')?.valueChanges.pipe(
      takeUntilDestroyed(this.destroyRef)
    ).subscribe((optimizer: string) => {
      const lrControl = this.form.get('learning_rate');
      if (!lrControl) return;
      const defaults: Record<string, number> = {
        'AdamW': 0.0001,
        'AdamW8bit': 0.0001,
        'Prodigy': 1.0,
        'ProdigyPlusSF': 1.0,
        'SophiaH': 0.0001,
        'SophiaG': 0.0001,
        'Lion': 0.0001,
        'Adafactor': 0.0001,
        'StableAdamW': 0.0001,
        'Shampoo': 0.0001,
        'RAdam': 0.0001,
        'AdEMAMix': 0.0001,
      };
      if (defaults[optimizer] !== undefined) {
        lrControl.setValue(defaults[optimizer]);
      }
      // Reset LR scaling for adaptive optimizers (they adapt LR internally)
      const scaleControl = this.form.get('lr_scale_mode');
      if (scaleControl && (optimizer === 'Prodigy' || optimizer === 'ProdigyPlusSF')) {
        scaleControl.setValue('none');
      }
    });

    // The guidance target follows the distillation handling it belongs to (unless typed).
    this.form.get('distillation_handling')?.valueChanges.pipe(
      takeUntilDestroyed(this.destroyRef)
    ).subscribe(() => {
      this._seedGuidanceScale();
      this._seedGuidanceSchedule();
    });

    // Auto-set LR when Adafactor relative_step is toggled
    this.form.get('adafactor_relative_step')?.valueChanges.pipe(
      takeUntilDestroyed(this.destroyRef)
    ).subscribe((enabled: boolean) => {
      const lrControl = this.form.get('learning_rate');
      if (!lrControl) return;
      if (this.form.get('optimizer_type')?.value === 'Adafactor') {
        lrControl.setValue(enabled ? 1.0 : 0.0001);
      }
    });

    // Auto-filter dependent fields (e.g. backend_map restrictions)
    properties.forEach(prop => {
      let parentKey = prop.schema.depends_on;
      if (!parentKey && prop.schema.backend_map) {
        // Fallback heuristics if 'depends_on' is missing but backend_map is present
        if (prop.key === 'quantization') parentKey = 'quantization_backend';
        else if (prop.key === 'te_quantization') parentKey = 'te_quantization_backend';
      }

      if (parentKey && this.form.get(parentKey) && this.form.get(prop.key)) {
        this.form.get(parentKey)?.valueChanges.pipe(
          takeUntilDestroyed(this.destroyRef)
        ).subscribe(() => {
          // When parent changes, re-evaluate dropdown options for child
          const childControl = this.form.get(prop.key);
          if (!childControl) return;

          const validOptions = this.getFilteredEnumOptions(prop);
          const currentValue = childControl.value;
          const isCurrentValueValid = validOptions.some(opt => opt.value === currentValue && !opt.disabled);

          if (!isCurrentValueValid) {
            // Get the first valid, non-disabled option, or default to empty string
            const firstValid = validOptions.find(opt => !opt.disabled);
            childControl.setValue(firstValid ? firstValid.value : '', { emitEvent: false });

            // When depends_on silently updates definition_id, sync the signal
            // so the header badge + source config modal reflect the new model
            if (prop.key === 'definition_id') {
              const newVal = firstValid ? firstValid.value : '';
              this.currentDefinitionId.set(newVal);
              this._lastKnownDefinitionId = newVal;
            }
          }
        });
      }
    });

    // Handle programmatic enable/disable states to avoid Angular [disabled] warnings
    const updateDisabledStates = () => {
      properties.forEach(prop => {
        if (prop.schema.depends_on) {
          const ctrl = this.form.get(prop.key);
          if (ctrl) {
            if (this.isFieldDisabled(prop.schema)) {
              if (ctrl.enabled) ctrl.disable({ emitEvent: false });
            } else {
              if (ctrl.disabled) ctrl.enable({ emitEvent: false });
            }
          }
        }
      });
    };

    // Run once on load; also after silent writes (emitEvent: false) that change a parent.
    this._updateDisabledStates = updateDisabledStates;
    updateDisabledStates();

    // Sync definition_id to reactive signal for UI updates. Setting the signal
    // here also seeds the capability descriptor for the initial definition via
    // `_capabilitiesEffect` — no explicit `_loadFieldCapabilities` call needed.
    this.currentDefinitionId.set(this.form.get('definition_id')?.value || '');
    this._lastKnownDefinitionId = this.form.get('definition_id')?.value || '';
    this._lastKnownModelFamily = this.form.get('model_family')?.value || '';

    this.form.get('definition_id')?.valueChanges.pipe(
      takeUntilDestroyed(this.destroyRef)
    ).subscribe(val => {
      // Check if user-initiated model change with existing targeted_layers
      if (!this._isTemplateApplying && val) {
        if (this._lastKnownDefinitionId && this._lastKnownDefinitionId !== val) {
          this._checkTargetLayersOnModelChange(this._lastKnownModelFamily, this._lastKnownDefinitionId);
        }
      }
      this._lastKnownDefinitionId = val || '';
      // Sync the tracking signal — `_capabilitiesEffect` reacts to this and
      // (re)loads the field-capability descriptor for the newly-selected
      // definition, so family-unsupported fields hide correctly.
      this.currentDefinitionId.set(val || '');
      // Trigger capabilities fetch for advanced VRAM card
      if (val && this.advancedVramCard) {
        this.advancedVramCard.loadCapabilities(val);
      }
    });

    // Watch model_family changes (definition_id auto-set uses emitEvent:false,
    // so we need this separate watcher for family-level changes)
    this.form.get('model_family')?.valueChanges.pipe(
      takeUntilDestroyed(this.destroyRef)
    ).subscribe((newFamily) => {
      if (!this._isTemplateApplying && this._lastKnownModelFamily !== newFamily) {
        this._checkTargetLayersOnModelChange(this._lastKnownModelFamily, this._lastKnownDefinitionId);
      }
      this._lastKnownModelFamily = newFamily || '';
    });

    // Re-run on any form value change
    this.form.valueChanges.pipe(
      takeUntilDestroyed(this.destroyRef)
    ).subscribe(() => {
      updateDisabledStates();
      this._updateLoraNamePreview();
      // Bump the form-version signal so the `segments` computed (and the
      // segmentsChanged output) recompute on form value changes — signals do
      // not track FormGroup mutations on their own.
      this.formVersion.update(v => v + 1);
    });

    // Initial preview render
    this._updateLoraNamePreview();
  }

  organizeGroups(properties: SchemaProp[]) {
    const groupMap: Record<string, SchemaProp[]> = {};
    const groupOrder = ['MODEL_SELECTION', 'BASE', 'CONCEPTS', 'STRATEGY', 'VIDEO', 'NETWORK', 'OPTIMIZER', 'OPTIMIZER_EXPERT', 'SAMPLING', 'ENGINE', 'OTHER'];

    properties.forEach(prop => {
      const groupName = prop.schema.group || 'OTHER';
      if (!groupMap[groupName]) groupMap[groupName] = [];
      groupMap[groupName].push(prop);
    });

    // Enforce logical sub-grouping within STRATEGY:
    //   save_every_n_steps → persist_latents → persist_embeddings
    //   resume_from_checkpoint → use_cached_latents → use_cached_embeddings
    const strategyFieldOrder = [
      'max_train_steps', 'train_batch_size', 'gradient_accumulation_steps',
      'gradient_checkpointing',
      'save_every_n_steps', 'keep_last_checkpoints',
      'persist_latents', 'persist_embeddings',
      'resume_from_checkpoint', 'use_cached_latents', 'use_cached_embeddings',
      'resolutions', 'bucketing_mode',
      'timestep_sampling', 'fixed_sigmas', 'logit_normal_mu', 'logit_normal_sigma',
      'noise_sampler', 'two_phase_warm_fraction', 'two_phase_transition_fraction',
      'two_phase_middle_width', 'two_phase_end_uniform',
      'band_table', 'band_table_floor', 'band_table_objective',
      'distillation_handling', 'distillation_guidance_scale', 'distillation_guidance_schedule',
    ];
    if (groupMap['STRATEGY']) {
      groupMap['STRATEGY'].sort((a, b) => {
        const ia = strategyFieldOrder.indexOf(a.key);
        const ib = strategyFieldOrder.indexOf(b.key);
        // Unknown keys go to the end, preserving their original relative order
        return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
      });
    }

    // Extract MODEL_SELECTION props for the hardcoded section, ordered into
    // three 2-column rows: (1) family · definition, (2) quant backends
    // (model · TE), (3) quantization (model · TE). Unknown keys fall to the end.
    const modelSelectionFieldOrder = [
      'model_family', 'definition_id',
      'quantization_backend', 'te_quantization_backend',
      'quantization', 'te_quantization',
    ];
    const modelSelectionProps = (groupMap['MODEL_SELECTION'] || []).slice().sort((a, b) => {
      const ia = modelSelectionFieldOrder.indexOf(a.key);
      const ib = modelSelectionFieldOrder.indexOf(b.key);
      return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
    });
    this.modelSelectionProps.set(modelSelectionProps);

    const groups = groupOrder
      .filter(name => name !== 'MODEL_SELECTION' && groupMap[name] && groupMap[name].length > 0)
      .map(name => ({
        name: this.formatGroupName(name),
        props: groupMap[name]
      }));

    // Catch-all for groups not in groupOrder
    Object.keys(groupMap).forEach(name => {
      if (!groupOrder.includes(name) && name !== 'MODEL_SELECTION') {
        groups.push({
          name: this.formatGroupName(name),
          props: groupMap[name]
        });
      }
    });

    this.groups.set(groups);
  }

  formatGroupName(name: string): string {
    const labels: Record<string, string> = {
      'BASE': 'General Settings',
      'MODEL_SELECTION': 'Model Selection',
      'STRATEGY': 'Training Dynamics',
      'VIDEO': 'Video Settings',
      'NETWORK': 'LoRA Parameters',
      'OPTIMIZER': 'Optimizer Settings',
      'OPTIMIZER_EXPERT': 'Expert Features',
      'ENGINE': 'Advanced Engine',
      'CONCEPTS': 'Concepts & Triggerwords',
      'SAMPLING': 'Sampling'
    };
    return labels[name] || name;
  }

  // ── Segment anchoring (B1) ──────────────────────────────────────────
  /**
   * Stable DOM id for a config segment, keyed by the group's *display* name
   * (as produced by formatGroupName). Used by the section anchors so the
   * shell TOC (B3) can scroll-spy / jump. Falls back to a slug for any
   * unmapped group so new groups still get a usable id.
   */
  segmentId(groupName: string): string {
    const map: Record<string, string> = {
      'Model Selection': 'model',
      'VRAM Budget': 'vram',
      'Concepts & Triggerwords': 'datasets',
      'General Settings': 'general',
      'Training Dynamics': 'dynamics',
      'Video Settings': 'video-settings',
      'LoRA Parameters': 'lora',
      'Optimizer Settings': 'optim',
      'Expert Features': 'expert',
      'Sampling': 'sampling',
      'Advanced Engine': 'advanced',
    };
    return map[groupName] ?? 'seg-' + groupName.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '');
  }

  // ── Segment summaries + status (B2) ─────────────────────────────────
  /**
   * Version counter bumped on every form valueChanges (see buildForm's
   * subscription). Read inside the `segments` computed so it recomputes when
   * the form mutates — signals do not track FormGroup value changes natively.
   */
  private formVersion = signal(0);

  /** Read a top-level control's value, or undefined if absent. */
  private _val(key: string): unknown {
    return this.form?.get(key)?.value;
  }

  /** True when a value is meaningfully present (not null/undefined/''). */
  private _present(v: unknown): boolean {
    return v !== null && v !== undefined && v !== '';
  }

  /** Resolve the props belonging to a segment label (for validity checks). */
  private _propsForLabel(label: string): SchemaProp[] {
    if (label === 'Model Selection') return this.modelSelectionProps();
    const group = this.groups().find(g => g.name === label);
    return group ? group.props : [];
  }

  /** True if any non-hidden control in the label's group is invalid. */
  private _groupHasInvalid(label: string): boolean {
    return this._propsForLabel(label).some(p => {
      if (this.shouldHideField(p.schema, p.key)) return false;
      return !!this.form.get(p.key)?.invalid;
    });
  }

  /**
   * True if the user has meaningfully configured a group — i.e. any visible
   * field holds a non-default value (a toggle switched on, a number changed, a
   * list populated). Used to flip optional segments (Advanced Engine, Expert
   * Features) from 'idle' to active when e.g. EMA is enabled.
   */
  private _groupIsConfigured(label: string): boolean {
    return this._propsForLabel(label).some(p => {
      if (this.shouldHideField(p.schema, p.key)) return false;
      const v = this.form.get(p.key)?.value;
      const def = p.schema?.default;
      if (typeof v === 'boolean') return v !== (def ?? false);
      if (Array.isArray(v)) return v.length > 0;
      if (v === null || v === undefined || v === '') return false;
      if (def !== undefined && def !== null) return String(v) !== String(def);
      return true;
    });
  }

  /**
   * One-line value summary for a segment header (e.g. "rank 16 / α 8").
   * Derives the Hi-Fi one-liners from current form state. Any missing piece
   * is omitted gracefully — never renders 'undefined'/'null'. Returns '' when
   * a segment has no crisp summary so the slot does not render.
   */
  segmentSummary(groupName: string): string {
    switch (groupName) {
      case 'Model Selection': {
        const name = this.selectedDefinition()?.name;
        if (this._present(name)) return String(name);
        const defId = this._val('definition_id');
        return this._present(defId) ? String(defId) : '';
      }
      case 'VRAM Budget': {
        const report = this.vramReport();
        if (!report) return '';
        const used = (report.peak_mb / 1024).toFixed(1);
        const total = (report.available_mb / 1024).toFixed(1);
        return `${used} / ${total} GB · ${report.fits ? 'fits' : 'over'}`;
      }
      case 'Concepts & Triggerwords': {
        const n = this.getFormArray('datasets')?.length ?? 0;
        if (n <= 0) return '';
        return `${n} dataset${n === 1 ? '' : 's'}`;
      }
      case 'Training Dynamics': {
        const parts: string[] = [];
        const steps = this._val('max_train_steps');
        if (this._present(steps)) parts.push(`${steps} steps`);
        const batch = this._val('train_batch_size');
        if (this._present(batch)) parts.push(`batch ${batch}`);
        return parts.join(' · ');
      }
      case 'LoRA Parameters': {
        const parts: string[] = [];
        const rank = this._val('network_rank');
        if (this._present(rank)) parts.push(`rank ${rank}`);
        const alpha = this._val('network_alpha');
        if (this._present(alpha)) parts.push(`α ${alpha}`);
        return parts.join(' / ');
      }
      case 'Optimizer Settings': {
        const parts: string[] = [];
        const opt = this._val('optimizer_type');
        if (this._present(opt)) parts.push(String(opt));
        const lr = this._val('learning_rate');
        if (this._present(lr)) parts.push(String(lr));
        const sched = this._val('lr_scheduler');
        if (this._present(sched)) parts.push(String(sched));
        return parts.join(' · ');
      }
      case 'Sampling': {
        const every = Number(this._val('sample_every_n_steps') ?? 0);
        if (every <= 0) return '';
        const prompts = this.getFormArray('sample_prompts')?.length ?? 0;
        const parts = [`every ${every} steps`];
        if (prompts > 0) parts.push(`${prompts} prompt${prompts === 1 ? '' : 's'}`);
        return parts.join(' · ');
      }
      default:
        // General Settings, Expert Features, Advanced Engine, etc.
        return '';
    }
  }

  /**
   * Status indicator for a segment header: 'success' | 'warning' | 'idle' | null.
   * Rendered as a chip — success → "✓ OK", warning → "⚠ attn", idle → "idle".
   *
   * The "OK" check, per section:
   *   • VRAM Budget        → success when the estimate fits, warning when over,
   *                          null when no estimate yet.
   *   • Sampling           → success when `sample_every_n_steps` > 0, else idle.
   *   • Advanced Engine /
   *     Expert Features    → success when any field is set to a non-default
   *                          value (e.g. EMA enabled), else idle. (Optional.)
   *   • All other sections → warning if any visible field is invalid, else
   *                          success (they have required values with defaults).
   */
  segmentStatus(groupName: string): 'success' | 'warning' | 'idle' | null {
    if (groupName === 'VRAM Budget') {
      const report = this.vramReport();
      if (!report) return null;
      return report.fits ? 'success' : 'warning';
    }

    if (this._groupHasInvalid(groupName)) return 'warning';

    // Sampling is active (not idle) once a sampling interval is set.
    if (groupName === 'Sampling') {
      return Number(this._val('sample_every_n_steps') ?? 0) > 0 ? 'success' : 'idle';
    }

    // Optional sections become active once the user enables/changes anything.
    if (groupName === 'Advanced Engine' || groupName === 'Expert Features') {
      return this._groupIsConfigured(groupName) ? 'success' : 'idle';
    }

    return 'success';
  }

  /**
   * Source-of-truth segment list for the shell TOC (B3), in DOM order:
   * Model Selection, VRAM Budget, then each non-hidden group. Reads
   * formVersion/vramReport/capabilities to establish reactive dependencies.
   */
  segments = computed<TrainingSegment[]>(() => {
    // Establish dependencies so this recomputes on the relevant changes.
    this.formVersion();
    this.vramReport();
    this.capabilities();

    const build = (label: string): TrainingSegment => ({
      id: this.segmentId(label),
      label,
      sub: this.segmentSummary(label),
      status: this.segmentStatus(label),
    });

    const out: TrainingSegment[] = [build('Model Selection'), build('VRAM Budget')];
    for (const group of this.groups()) {
      if (this.isGroupHidden(group)) continue;
      out.push(build(group.name));
    }
    return out;
  });

  // ── Launch UX (T10/T11) ─────────────────────────────────────────────
  /**
   * Sections (Model Selection + each visible group) that currently hold an
   * invalid, visible control — i.e. the reasons the launch is blocked. Emitted
   * in DOM order so `firstInvalidSegment` is the top-most one to jump to. Reuses
   * the same per-group validity check that drives the section-header "attn"
   * chips, and reads `formVersion`/`capabilities` so it recomputes as the form
   * mutates (signals don't track FormGroup value changes natively).
   */
  readonly invalidSegments = computed<{ id: string; label: string }[]>(() => {
    this.formVersion();
    this.capabilities();
    const out: { id: string; label: string }[] = [];
    const consider = (label: string) => {
      if (this._groupHasInvalid(label)) out.push({ id: this.segmentId(label), label });
    };
    consider('Model Selection');
    for (const group of this.groups()) {
      if (this.isGroupHidden(group)) continue;
      consider(group.name);
    }
    return out;
  });

  /** How many sections need attention (0 ⇒ the form is launch-ready). */
  readonly invalidSectionCount = computed(() => this.invalidSegments().length);

  /** The top-most section needing attention, or null when launch-ready. */
  readonly firstInvalidSegment = computed<{ id: string; label: string } | null>(
    () => this.invalidSegments()[0] ?? null,
  );

  /**
   * Expand (and smooth-scroll to) the first section that needs attention, so a
   * user is never left hunting for a validation error buried inside a collapsed
   * group. Wired to the launch bar's "N sections need attention" affordance.
   * No-op when the form is already valid.
   */
  jumpToFirstInvalid(): void {
    const target = this.firstInvalidSegment();
    if (!target) return;
    this.expandSegment(target.id);
    // Scroll on the next tick so the just-expanded group body is laid out.
    // Guarded for headless/unit runs where the section element isn't mounted.
    setTimeout(() => {
      const behavior: ScrollBehavior = this._prefersReducedMotion() ? 'auto' : 'smooth';
      document.getElementById(target.id)?.scrollIntoView({ behavior, block: 'start' });
    });
  }

  private _prefersReducedMotion(): boolean {
    return typeof window !== 'undefined'
      && typeof window.matchMedia === 'function'
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  /**
   * Compact peak-VRAM echo for the sticky launch bar (e.g. "20.0 / 96.0 GB").
   * Reuses the live VRAM report — never recomputes the estimate.
   */
  readonly stickyPeakVram = computed(() => {
    const v = this.vramReport();
    if (!v) return null;
    const peak = (v.peak_mb / 1024).toFixed(1);
    const total = ((v.total_mb || v.available_mb) / 1024).toFixed(1);
    return `${peak} / ${total} GB`;
  });

  /** Compact wall-time echo for the sticky launch bar. Reuses the estimate. */
  readonly stickyWallTime = computed(() => this.estimate()?.wall_time?.display ?? null);

  /** Emits the segment list whenever it changes, for the shell to render a TOC. */
  segmentsChanged = output<TrainingSegment[]>();

  private _segmentsEmitEffect = effect(() => {
    this.segmentsChanged.emit(this.segments());
  });

  /** Re-broadcasts the engine's live VRAM report so the shell rail can render it. */
  vramReportChanged = output<VRAMReport | null>();

  private _vramEmitEffect = effect(() => {
    this.vramReportChanged.emit(this.vramReport());
  });

  /** Re-broadcasts the full calibrated estimate for the shell's estimate wall. */
  estimateChanged = output<TrainingEstimate | null>();

  private _estimateEmitEffect = effect(() => {
    this.estimateChanged.emit(this.estimate());
  });

  resolveSchema(schema: SchemaNode | undefined): SchemaNode {
    if (!schema) return {};
    const root = this.schema();
    const definitions = root?.$defs || root?.definitions || {};
    if (schema.$ref) {
      const refKey = schema.$ref.split('/').pop();
      if (refKey && definitions[refKey]) {
        return collapseNullableUnion({ ...definitions[refKey], ...schema });
      }
    }
    return collapseNullableUnion(schema);
  }

  getFormArray(key: string): FormArray {
    return this.form.get(key) as FormArray;
  }

  addArrayItem(key: string, itemSchemaRef: SchemaNode | undefined) {
    const itemSchema = this.resolveSchema(itemSchemaRef);
    const array = this.getFormArray(key);

    if (itemSchema.properties) {
      // Object
      const itemProps = itemSchema.properties || {};
      const group: any = {};

      for (const pKey in itemProps) {
        const pSchema = this.resolveSchema(itemProps[pKey]);
        // Array-typed nested props (e.g. control_images: list[str]) must seed an
        // array, not '' — otherwise the string[] field submits a bare string and
        // backend `list[str]` validation rejects it.
        const emptyDefault = pSchema.type === 'array' ? [] : '';
        let defaultValue = pSchema.default !== undefined ? pSchema.default : emptyDefault;

        // Pick first enum value as default if currently empty
        if (pSchema.enum && pSchema.enum.length > 0 && (defaultValue === '' || defaultValue === undefined)) {
          defaultValue = pSchema.enum[0];
        }

        // A new sample-prompt row shows the selected definition's sampling defaults (the value
        // the sampler will execute), not an empty box.
        let seeded = false;
        if (key === 'sample_prompts' && (defaultValue === null || defaultValue === '')) {
          const seed = this._sampleSeedFor(pKey, this.capabilities()?.defaults);
          if (seed !== undefined) {
            defaultValue = seed;
            seeded = true;
          }
        }

        group[pKey] = new FormControl(defaultValue);
        if (seeded) this._seedOwned.add(group[pKey]);
      }
      array.push(this.fb.group(group));
    } else {
      // Primitive
      let defaultValue = itemSchema.default !== undefined ? itemSchema.default : '';
      if (itemSchema.type === 'integer' || itemSchema.type === 'number') {
        defaultValue = defaultValue || 0;
      }

      const validators = [];
      if (key === 'resolutions') {
        validators.push((control: AbstractControl): ValidationErrors | null => {
          const val = parseInt(control.value);
          return (val > 0 && val % 32 === 0) ? null : { 'mod32': true };
        });
      }

      array.push(new FormControl(defaultValue, validators));
    }
  }

  // --- Resolution Helpers ---
  isPreset(val: unknown): boolean {
    return [512, 768, 1024, 1280, 1536].includes(parseInt(String(val)));
  }

  isResolutionSelected(res: number): boolean {
    const array = this.getFormArray('resolutions');
    if (!array) return false;
    return array.value.some((id: unknown) => parseInt(String(id)) === res);
  }

  toggleResolution(res: number) {
    const array = this.getFormArray('resolutions');
    if (!array) return;

    const index = array.value.findIndex((v: unknown) => parseInt(String(v)) === res);
    if (index >= 0) {
      array.removeAt(index);
    } else {
      array.push(new FormControl(res, [(control: AbstractControl): ValidationErrors | null => {
        const val = parseInt(control.value);
        return (val > 0 && val % 32 === 0) ? null : { 'mod32': true };
      }]));
    }
  }

  removeArrayItem(key: string, index: number) {
    this.getFormArray(key).removeAt(index);
  }

  // --- Dynamic Dropdown Filtering ---

  /**
   * Returns a filtered list of `{value, label, disabled}` based on a dynamically injected `backend_map`.
   */
  getFilteredEnumOptions(prop: SchemaProp): { value: string, label: string, disabled: boolean }[] {
    const defaultOptions = (prop.schema.enum || []).map((opt: string, idx: number) => {
      const label = prop.schema.enum_labels && prop.schema.enum_labels[idx] ? prop.schema.enum_labels[idx] : opt;
      return { value: opt, label: label, disabled: false };
    });

    // If there is no backend_map injected, fallback to standard enum mapping
    if (!prop.schema.backend_map) {
      return defaultOptions;
    }

    // Retrieve the backend value from the form
    let backendKey = prop.schema.depends_on;
    if (!backendKey) {
      // Fallback heuristics if 'depends_on' is missing
      if (prop.key === 'quantization') backendKey = 'quantization_backend';
      else if (prop.key === 'te_quantization') backendKey = 'te_quantization_backend';
    }

    const currentBackend = backendKey ? this.form.get(backendKey)?.value : 'auto';
    const capabilities = prop.schema.backend_map;

    // If backend is 'auto', do not disable anything
    if (!currentBackend || currentBackend === 'auto') {
      return defaultOptions;
    }

    // If a specific backend is selected, check its supported schemes logic
    const backendData = capabilities[currentBackend];
    if (!backendData) {
      return defaultOptions; // Unknown backend, show all just in case
    }

    const supportedSchemes: string[] = Array.isArray(backendData) ? backendData : (backendData.schemes || []);

    return defaultOptions.map((opt: { value: string, label: string, disabled: boolean }) => {
      // 'none' or 'bf16' are universally available across backends
      if (opt.value === 'none' || opt.value === 'bf16') {
        return opt;
      }

      // Check if the current option is explicitly supported by the selected backend
      if (!supportedSchemes.includes(opt.value)) {
        return { ...opt, disabled: true, label: `${opt.label} (Not supported by ${currentBackend})` };
      }

      return opt;
    }).filter((opt: { value: string, label: string, disabled: boolean }) => !(prop.schema.hide_unsupported && opt.disabled));
  }

  // --- Distillation handling ---

  /** Display labels of the distillation handlings. */
  static readonly DISTILLATION_LABELS: Record<string, string> = {
    adapter: 'Training adapter',
    contrastive_guidance: 'Contrastive guidance',
    both: 'Both',
    none: 'None',
  };

  private _distillationSchemaCache: { base: SchemaNode; key: string; schema: SchemaNode } | null = null;

  /**
   * The schema a field renders with. `distillation_handling` offers only the handlings the
   * selected definition allows (`capabilities.distillation.handlings`), labelled; every other
   * field renders its own schema. The narrowed schema is cached so the child input keeps one
   * object while nothing changes.
   */
  fieldSchema(prop: SchemaProp): SchemaNode {
    if (prop.key !== 'distillation_handling') return prop.schema;
    const descriptor = this.distillation();
    if (!descriptor) return prop.schema;
    const key = descriptor.handlings.join(',');
    const cached = this._distillationSchemaCache;
    if (cached && cached.base === prop.schema && cached.key === key) return cached.schema;
    const schema: SchemaNode = {
      ...prop.schema,
      enum: [...descriptor.handlings],
      options_labels: Object.fromEntries(
        descriptor.handlings.map((h) => [h, TrainingDynamicConfigComponent.DISTILLATION_LABELS[h] ?? h]),
      ),
    };
    this._distillationSchemaCache = { base: prop.schema, key, schema };
    return schema;
  }

  /**
   * Keep the distillation controls valid for the selected definition: a handling it does not
   * allow (or none yet) becomes its `default_handling`, and the guidance target follows the
   * handling (3.5 for contrastive guidance, 2.5 with the adapter too, for MiniMax-H3-Image)
   * unless the user typed one. A definition that is not distilled changes nothing: its fields
   * are hidden and stripped at submit. Writes never emit events or mark anything dirty.
   */
  syncDistillationControls(): void {
    const descriptor = this.distillation();
    const handling = this.form.get('distillation_handling');
    if (!descriptor || !handling) return;
    if (!descriptor.handlings.includes(handling.value)) {
      handling.setValue(descriptor.default_handling, { emitEvent: false });
    }
    const schedule = this.form.get('distillation_guidance_schedule');
    if (schedule && !descriptor.guidance_schedules.includes(schedule.value)) {
      schedule.setValue(descriptor.default_guidance_schedule, { emitEvent: false });
    }
    this._seedGuidanceScale();
    this._seedGuidanceSchedule();
    // The writes above emit nothing, so a default handling with guidance would leave the
    // guidance controls disabled (and out of the submitted value) until the next edit.
    this._updateDisabledStates?.();
  }

  /** Seed the guidance target from the current handling's default, unless the user set one. */
  private _seedGuidanceScale(): void {
    const descriptor = this.distillation();
    const scale = this.form.get('distillation_guidance_scale');
    const handling = this.form.get('distillation_handling')?.value;
    if (!descriptor || !scale || scale.dirty) return;
    const next = descriptor.guidance_scale_defaults[handling];
    if (next === undefined || next === null) return;
    const current = scale.value;
    const empty = current === null || current === undefined || current === '';
    if (!empty && current !== this._seededGuidanceScale) return; // a template's or job's value
    if (current !== next) scale.setValue(next, { emitEvent: false });
    this._seededGuidanceScale = next;
  }

  /** Seed the guidance schedule from the current handling's default, unless the user chose one. */
  private _seedGuidanceSchedule(): void {
    const descriptor = this.distillation();
    const schedule = this.form.get('distillation_guidance_schedule');
    const handling = this.form.get('distillation_handling')?.value;
    if (!descriptor || !schedule || schedule.dirty) return;
    const next = descriptor.guidance_schedule_defaults?.[handling];
    if (!next) return;
    const current = schedule.value;
    const empty = current === null || current === undefined || current === '';
    if (!empty && current !== this._seededGuidanceSchedule) return; // a template's or job's value
    if (current !== next) schedule.setValue(next, { emitEvent: false });
    this._seededGuidanceSchedule = next;
  }

  /**
   * Same as above, but for arrays of objects where the form control lives inside a FormArray.
   */
  getFilteredNestedEnumOptions(nestedProp: SchemaProp, arrayKey: string, dsIdx: number): { value: string, label: string, disabled: boolean }[] {
    const defaultOptions = (nestedProp.schema.enum || []).map((opt: string, idx: number) => {
      const label = nestedProp.schema.enum_labels && nestedProp.schema.enum_labels[idx] ? nestedProp.schema.enum_labels[idx] : opt;
      return { value: opt, label: label, disabled: false };
    });

    if (!nestedProp.schema.backend_map || !nestedProp.schema.depends_on) {
      return defaultOptions;
    }

    const backendKey = nestedProp.schema.depends_on;
    const formGroup = this.getFormArray(arrayKey).at(dsIdx);
    const currentBackend = formGroup?.get(backendKey)?.value || 'auto';
    const capabilities = nestedProp.schema.backend_map;

    if (!currentBackend || currentBackend === 'auto') return defaultOptions;

    const backendData = capabilities[currentBackend];
    if (!backendData) return defaultOptions;

    const supportedSchemes: string[] = Array.isArray(backendData) ? backendData : (backendData.schemes || []);

    return defaultOptions.map((opt: { value: string, label: string, disabled: boolean }) => {
      if (opt.value === 'none' || opt.value === 'bf16') return opt;
      if (!supportedSchemes.includes(opt.value)) {
        return { ...opt, disabled: true, label: `${opt.label} (Not supported by ${currentBackend})` };
      }
      return opt;
    }).filter((opt: { value: string, label: string, disabled: boolean }) => !(nestedProp.schema.hide_unsupported && opt.disabled));
  }

  toggleIgnoreFilter(index: number) {
    const ctrl = this.getFormArray('datasets').at(index).get('ignore_filter');
    if (ctrl) ctrl.setValue(!ctrl.value);
  }

  isPrimitiveArrayForKey(key: string, properties: SchemaProp[]): boolean {
    const prop = properties.find(p => p.key === key);
    if (!prop || (prop.schema && prop.schema.type !== 'array')) return false;
    const items = this.resolveSchema(prop.schema.items);
    return !items.properties;
  }

  isPrimitiveArray(key: string): boolean {
    return this.isPrimitiveArrayForKey(key, this.properties());
  }

  getArrayItemProps(itemSchemaRef: SchemaNode | undefined): SchemaProp[] {
    const itemSchema = this.resolveSchema(itemSchemaRef);
    const props = itemSchema.properties || {};
    return Object.keys(props)
      .map(key => ({ key, schema: this.resolveSchema(props[key]) }))
      .filter(p => !p.schema.hidden);
  }

  getInlineGroups(props: SchemaProp[]): { name: string, props: SchemaProp[] }[] {
    const map: Record<string, SchemaProp[]> = {};
    for (const prop of props) {
      const ig = prop.schema.inline_group;
      if (ig) {
        if (!map[ig]) map[ig] = [];
        map[ig].push(prop);
      }
    }
    return Object.keys(map).map(name => ({ name, props: map[name] }));
  }

  isFirstInlineGroupProp(key: string, props: SchemaProp[]): boolean {
    const group = props.find(p => p.key === key)?.schema.inline_group;
    if (!group) return false;
    return props.find(p => p.schema.inline_group === group)?.key === key;
  }

  getInlineGroupProps(groupName: string, props: SchemaProp[]): SchemaProp[] {
    return props.filter(p => p.schema.inline_group === groupName);
  }


  isNumber(schema: SchemaNode): boolean {
    return schema.type === 'number' || schema.type === 'integer';
  }

  isBoolean(schema: SchemaNode): boolean {
    return schema.type === 'boolean';
  }

  isString(schema: SchemaNode): boolean {
    return schema.type === 'string' || !schema.type;
  }

  isObject(schema: SchemaNode): boolean {
    return schema.type === 'object';
  }

  isLongInput(key: string, schema: SchemaNode): boolean {
    return key === 'lora_name' || key === 'lora_prefix' || key === 'lora_suffix'
      || key === 'output_dir' || key === 'global_triggerword'
      || key === 'save_every_n_steps' || key === 'resume_from_checkpoint'
      || schema.type === 'array' || schema.input_type === 'path';
  }

  // --- Collapsible Groups ---
  toggleGroup(groupName: string) {
    this.collapsedGroups.update(current => {
      const next = new Set(current);
      if (next.has(groupName)) {
        next.delete(groupName);
      } else {
        next.add(groupName);
      }
      return next;
    });
  }

  isGroupCollapsed(groupName: string): boolean {
    return this.collapsedGroups().has(groupName);
  }

  /**
   * Expand the collapsible group addressed by a TOC jump so its body is
   * visible when the shell scrolls to it. Matched by the same `segmentId()`
   * mapping the TOC uses. Model Selection / VRAM Budget are hard-coded,
   * always-open sections (not in `groups()`), so those ids are a safe no-op.
   */
  expandSegment(id: string): void {
    const group = this.groups().find(g => this.segmentId(g.name) === id);
    if (!group || !this.collapsedGroups().has(group.name)) return;
    this.collapsedGroups.update(current => {
      const next = new Set(current);
      next.delete(group.name);
      return next;
    });
  }

  /** Hide an entire group when ALL its fields are hidden by depends_on */
  isGroupHidden(group: { name: string, props: SchemaProp[] }): boolean {
    return group.props.length > 0 && group.props.every(p => this.shouldHideField(p.schema, p.key));
  }

  // --- Conditional Field Disable ---
  isFieldDisabled(schema: SchemaNode): boolean {
    if (!schema.depends_on) return false;
    const dep: string = schema.depends_on;

    // OR multi-field: "fieldA:!none|fieldB:!none" — enabled when ANY condition passes
    if (dep.includes('|')) {
      const parts = dep.split('|');
      // Disabled only if ALL parts say "disabled"
      return parts.every(part => this._checkSingleDep(part));
    }

    return this._checkSingleDep(dep);
  }

  private _checkSingleDep(dep: string): boolean {
    // Value-matching: "field:value" or "field:!value" (negation) or "field:val1,val2"
    if (dep.includes(':')) {
      const [field, expectedValues] = dep.split(':', 2);
      const currentValue = this.form.get(field)?.value;
      // Negation support: "field:!0" means disabled when field equals 0
      if (expectedValues.startsWith('!')) {
        const negatedValues = expectedValues.slice(1).split(',');
        return negatedValues.includes(String(currentValue));
      }
      const allowedValues = expectedValues.split(',');
      return !allowedValues.includes(currentValue);
    }
    // Boolean: disabled if parent is falsy
    const parentValue = this.form.get(dep)?.value;
    return !parentValue;
  }



  shouldHideField(schema: SchemaNode, key?: string): boolean {
    if (schema.hidden) return true;
    // Hide fields the selected model family does not support
    // (capability descriptor: field_visibility[key].supported === false).
    // Reading the capabilities() signal here lets template-invoked calls
    // re-evaluate under OnPush when the descriptor loads.
    const caps = this.capabilities();
    if (key && isFieldHidden(caps, key)) return true;
    if (!schema.depends_on) return false;
    const dep: string = schema.depends_on;

    // OR multi-field: "fieldA:!none|fieldB:!none" — show when ANY condition passes
    if (dep.includes('|')) {
      const parts = dep.split('|');
      // Hide only if ALL parts say "hide"
      return parts.every(part => this._shouldHideSingleDep(part));
    }

    return this._shouldHideSingleDep(dep);
  }

  private _shouldHideSingleDep(dep: string): boolean {
    // Only hide for value-matching depends_on (enum sub-fields)
    if (dep.includes(':')) {
      const [field, expectedValues] = dep.split(':', 2);
      const currentValue = this.form.get(field)?.value;
      // Negation support: "field:!0" means hide when field equals 0
      if (expectedValues.startsWith('!')) {
        const negatedValues = expectedValues.slice(1).split(',');
        return negatedValues.includes(String(currentValue));
      }
      // Support comma-separated values: "optimizer_type:AdamW,AdamW8bit"
      const allowedValues = expectedValues.split(',');
      return !allowedValues.includes(currentValue);
    }
    // Boolean depends_on: show but disable (don't hide)
    return false;
  }

  // --- Dataset Autocomplete ---

  onSubmit() {
    if (this.form.valid) {
      const raw = this.form.value;
      const schema = this.schema();
      if (schema?.properties) {
        // Strip fields that are hidden due to depends_on mismatch
        // (but NOT fields with hidden:true — those are just visually hidden
        // and rendered by custom components like TargetLayersCard)
        for (const [key, propSchema] of Object.entries(schema.properties)) {
          const ps = propSchema;
          // Strip depends_on-hidden AND family-unsupported (capability-hidden)
          // fields so stale values are never submitted. Passing `key` lets
          // shouldHideField also consult the capability descriptor.
          if (!ps.hidden && this.shouldHideField(ps, key)) {
            delete raw[key];
          }
        }
        // Strip targeted_layers when empty (= filtering OFF, train all layers)
        if (Array.isArray(raw['targeted_layers']) && raw['targeted_layers'].length === 0) {
          delete raw['targeted_layers'];
        }
        // Strip adaptive_targeting_config when the feature is OFF. Its
        // depends_on is a BOOLEAN dependency, and _shouldHideSingleDep never
        // hides those ("show but disable"), so the generic depends_on strip
        // above does not cover it — without this an off run would still carry
        // the card's materialized knobs into the job config.
        //
        // Deliberately NOT guarded on `'adaptive_targeting' in raw`: the hidden
        // -field loop above runs FIRST and deletes the toggle outright for a
        // family whose capability descriptor hides it — an absent toggle is the
        // strongest possible "feature off", not a reason to keep the config.
        if (!isTruthyFlag(raw['adaptive_targeting'])) {
          delete raw['adaptive_targeting_config'];
        }
      }
      // Nested (per-item) capability strip: fields the selected family doesn't
      // support (e.g. `masking_enabled` on a paired edit model) must never reach
      // the backend from an array row either, even if the form model still
      // carries a stale value. Mirrors the top-level strip using the SAME
      // field_visibility descriptor (isFieldHidden) — no parallel rule system.
      this._stripHiddenNestedFields(raw);
      // Coerce numeric fields to real numbers before sending to the backend.
      // Number inputs render as `[type]="'number'"` (a property binding), so
      // Angular's NumberValueAccessor — whose selector is the *static*
      // `input[type=number]` — never attaches; the string DefaultValueAccessor
      // is used instead, and any EDITED numeric field reaches here as a string
      // ("0", "25", "0.3"). Untouched fields keep their numeric default, which
      // is why an untouched target_fps stayed `0` but an edited one became "0".
      // The backend stores the config verbatim and the trainer reads it raw, so
      // a stray "0" zeroed video fps resolution. This is the single point where
      // the config leaves the form — coerce here so the payload is always typed.
      coerceConfigNumbers(raw, schema);

      // Resolve {placeholder} tokens in lora_name before sending to backend
      if (raw.lora_name) {
        raw.lora_name = raw.lora_name.replace(/\{(\w+)\}/g, (_: string, key: string) => {
          const val = raw[key];
          return val !== undefined && val !== null && val !== '' ? String(val) : '';
        });
      }
      // Attach active project scope so the job is linked to the project
      const pid = this.projectId();
      if (pid) {
        raw.project_id = pid;
      }
      // Link the job back to the template it was built from, so a later
      // "Reload into Training" can re-select that exact template (and recreate
      // it only if it was since deleted). Skip the bare default — there's no
      // real, editable template to link to. Stored in config alongside
      // project_id/job_id (no schema change needed; persisted with the job).
      const selector = this.templateSelector;
      if (selector) {
        const tplId = selector.activeTemplateId();
        const tpl = selector.activeTemplate();
        if (tplId && tplId !== 'default' && tpl && !tpl.is_default && !tpl.readonly) {
          raw.template_id = tplId;
          raw.template_name = tpl.name;
        }
      }
      this.configSubmitted.emit(raw);
    }
  }

  /**
   * Strip family-unsupported fields from array-of-object rows in the submit
   * payload. `field_visibility` is a FLAT map keyed by bare field name (the
   * backend gates nested keys like `masking_enabled` there just like top-level
   * ones), so any array item property whose key is capability-hidden is deleted
   * — the exact descriptor + helper the top-level strip uses. Fail-open: no
   * descriptor ⇒ nothing stripped.
   */
  private _stripHiddenNestedFields(raw: Record<string, unknown>): void {
    const caps = this.capabilities();
    if (!caps) return;
    for (const value of Object.values(raw)) {
      if (!Array.isArray(value)) continue;
      for (const item of value) {
        if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
        const row = item as Record<string, unknown>;
        for (const key of Object.keys(row)) {
          if (isFieldHidden(caps, key)) delete row[key];
        }
      }
    }
  }

  /** Called by AdvancedVramCard when block swap sliders change. */
  onBlockSwapChanged(config: Record<string, number>): void {
    const control = this.form.get('block_swap_config');
    if (control) {
      control.setValue(config);
    }
  }

  /** Push form's block_swap_config values to the AdvancedVramCard sliders. */
  private _syncBlockSwapFromForm(): void {
    const val = this.form.get('block_swap_config')?.value;
    if (val && typeof val === 'object' && Object.keys(val).length > 0 && this.advancedVramCard) {
      this.advancedVramCard.setSwapValues(val);
    }
  }

  // ── Model Source Override ────────────────────────────────────────────

  /** Fetch the source override for a definition and populate the badge signal. */
  private loadSourceOverride(defId: string): void {
    // Seed the store so cross-tab updates flow through byId; mirror the
    // result into the local badge signal once seeded.
    void this.registryStore.loadFor(defId)
      .then(() => this.modelSourceOverride.set(this.registryStore.byId(defId)() ?? null))
      .catch(() => this.modelSourceOverride.set(null));
  }

  /** Called by the modal after saving or resetting a source override. */
  onSourceOverrideSaved(override: ModelSourceOverride | null): void {
    this.modelSourceOverride.set(override);
    // The modal already persisted the change through RegistryStore;
    // no extra refetch needed — the store row reflects the new value
    // and the badge effect will keep this signal in sync on the next
    // store mutation.
  }
}
