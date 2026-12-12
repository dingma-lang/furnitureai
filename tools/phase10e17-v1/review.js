/* Phase E17 adds draft projects to the existing E15 browser editor. */
'use strict';
(async function () {
  const $ = selector => document.querySelector(selector);
  const field = name => form.elements.namedItem(name);
  const key = location.pathname.split('/')[2];
  for (const c of categories) {
    field('complete_' + c).querySelector('[value=reviewed_absent]').remove();
  }
  $('#completeness').previousElementSibling.textContent =
    'For each category choose unknown, partial or complete. Describe what you inspected. A reviewed absence needs specific evidence. Unreviewed areas stay ignored.';
  if (!location.pathname.startsWith('/review/')) {
    // An intake for a second photo must not inherit the first creator or grant.
    $('#file').addEventListener('change', () => {
      for (const input of form.querySelectorAll('[name]')) {
        if (input.type === 'checkbox') input.checked = false;
        else if (input.tagName === 'SELECT') input.selectedIndex = 0;
        else input.value = '';
      }
      $('#identity').textContent = '';
    });
    $('aside').textContent = 'Use a privately provided, authorized still JPEG, PNG or WebP up to 12 MiB. Choose the exact file first, then its collection slot. Keep exported metadata and permission evidence in private storage.';
    const slots = (await (await fetch('/slots')).json()).slots;
    const slot = el('select','');
    slot.add(new Option('Choose an intended collection slot',''));
    for (const s of slots) slot.add(new Option(s.slot+' · '+s.scene,s.slot));
    const label = el('label','Intended collection slot ');
    label.append(slot);
    rightsSection().prepend(label);
    function rightsSection() { return form.querySelector('fieldset'); }
    slot.onchange = () => {
      field('purpose').value = slots.find(s=>s.slot===slot.value)?.purpose || '';
    };
    $('#file').addEventListener('change', () => { slot.selectedIndex=0; });
    const receipt = el('button','Export permission intake before annotation');
    receipt.type='button'; receipt.id='exportIntake';
    rightsSection().append(receipt);
    receipt.onclick=()=>{
      if (!form.reportValidity() || !imageInfo || !permissionHash ||
          !slots.some(s=>s.slot===slot.value && s.purpose===value('purpose'))) {
        status('Choose the matching slot and complete the photograph and permission fields first.');return;
      }
      if (imageInfo.bytes>12*1024*1024) { status('Creator pilot maximum is 12 MiB per photograph.'); return; }
      if (value('purpose')==='independent_evaluation' && value('exposure')!=='not_model_exposed_attested') {
        status('Independent intake requires an explicit unexposed attestation.');return;
      }
      const record={schema,taxonomy_version:'modern-room-seven-v1-chair-includes-seating-stools',
        slot:slot.value,photo_ids:[value('photo_id')],photo:imageInfo,creator_id:value('creator_id'),
        source:value('source'),credit:value('credit'),source_group_id:value('source_group_id'),
        room_group_ids:[value('room_id')],capture_group_id:value('capture_group_id'),purpose:value('purpose'),
        permission_date:value('permission_date'),permission_evidence:value('permission_evidence'),
        permission_evidence_sha256:permissionHash,exposure_status:value('exposure'),
        scopes:Object.fromEntries(['storage','annotation_and_modification','model_training_or_evaluation',
          'commercial_model_distribution'].map(k=>[k,checked(k)])),explicit_confirmation:checked('confirm'),
        orientation_explicitly_checked:checked('orientation'),privacy_and_third_party_rights_resolved:checked('privacy'),
        class_completeness:Object.fromEntries(categories.map(c=>[c,{status:'unknown'}])),
        annotations:[],annotations_active:false,training_authorized:false,rights_status:'submitted_unverified'};
      const url=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}));
      const link=el('a','');link.href=url;link.download='private-intake-'+slot.value+'-'+crypto.randomUUID()+'.json';
      link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
      status('Exported private intake metadata only. Review the evidence and group checks before acceptance.');
    };
    return;
  }

  function el(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }
  const panel = el('section', '');
  form.prepend(panel);
  const rightsForm = form.querySelector('fieldset');
  rightsForm.hidden = true;
  rightsForm.disabled = true;
  $('#sourceBoxes').closest('label').hidden = true;
  const submit = form.querySelector('[type=submit]');
  submit.remove();
  form.onsubmit = event => event.preventDefault();
  $('aside').textContent = 'Private draft review. Save writes a new local revision. All labels remain inactive pending separate qualification.';
  const save = el('button', 'Save private draft');
  save.type = 'button';
  save.id = 'save';
  form.insertBefore(save, $('#status'));
  const saveState = el('span', '');
  saveState.id = 'revision';
  save.after(saveState);
  const tools = el('p', '');
  tools.append(el('span', 'Drag a box to move it. Drag its lower-right square to resize. For individual edges use the pixel fields below. '));
  const zoom = el('button', 'Inspect at original size');
  zoom.type = 'button';
  tools.append(zoom);
  const stage = $('#stage');
  const viewport = el('div', '');
  viewport.style.cssText = 'max-height:80vh;overflow:auto;';
  stage.before(tools, viewport);
  viewport.append(stage);
  zoom.onclick = () => {
    if (!imageInfo) return;
    const full = !stage.style.width;
    stage.style.maxWidth = full ? 'none' : '950px';
    stage.style.width = full ? imageInfo.width + 'px' : '';
    zoom.textContent = full ? 'Fit photograph' : 'Inspect at original size';
  };

  let dirty = false, ready = false, revision = 0, previousStates = {};
  function changed() {
    if (ready) { dirty = true; saveState.textContent = 'Unsaved changes'; }
  }
  window.addEventListener('beforeunload', event => {
    if (dirty) { event.preventDefault(); event.returnValue = ''; }
  });
  form.addEventListener('input', changed);
  const baseSnapshot = snapshot;
  snapshot = () => { baseSnapshot(); previousStates = {}; changed(); };
  $('#undo').addEventListener('click', () => { previousStates = {}; changed(); });
  const baseRender = render;
  render = () => {
    baseRender();
    const rects = [...overlay.children];
    let i = 0;
    annotations.forEach((a, index) => {
      // Evidence drafts survive rerenders. Changing evidence invalidates a prior decision.
      const article = $('#objects').children[index];
      const evidence = article.querySelector('input[type=text]');
      evidence.oninput = () => {
        if (a.decision !== 'proposal') {
          snapshot();
          a.decision = 'proposal';
          a.explicit_human_confirmation = false;
          a.evidence = evidence.value;
          const cursor = evidence.selectionStart;
          render();
          const edited = $('#objects').children[index].querySelector('input[type=text]');
          edited.focus();
          edited.setSelectionRange(cursor,cursor);
          return;
        }
        a.evidence = evidence.value;
      };
      if (a.decision === 'rejected') return;
      const r = rects[i++];
      r.dataset.index = index;
      r.style.cursor = 'move';
      const size = 12 * (imageInfo.width / Math.max(1, stage.clientWidth));
      const h = document.createElementNS(overlay.namespaceURI, 'rect');
      h.dataset.index = index;
      h.dataset.resize = 'true';
      Object.entries({x:a.box[2]-size, y:a.box[3]-size, width:size, height:size}).forEach(([k,v])=>h.setAttribute(k,v));
      h.style.cssText = 'fill:#006fc4;cursor:nwse-resize';
      overlay.append(h);
    });
  };
  const beginDraw = overlay.onpointerdown, endDraw = overlay.onpointerup;
  let drag = null;
  overlay.onpointerdown = event => {
    if (drawing) { beginDraw(event); return; }
    if (!imageInfo || event.button !== 0 || event.target.dataset.index === undefined) return;
    const index = Number(event.target.dataset.index);
    drag = {index, start:point(event), box:[...annotations[index].box], resize:!!event.target.dataset.resize};
    overlay.setPointerCapture(event.pointerId);
  };
  function dragBox(event) {
    const [x,y] = point(event), [a,b,c,d] = drag.box;
    const cap = (v,min,max) => Math.max(min,Math.min(max,v));
    let dx = x-drag.start[0], dy = y-drag.start[1];
    if (drag.resize) return [a,b,cap(c+dx,a+1,imageInfo.width),cap(d+dy,b+1,imageInfo.height)];
    dx = cap(dx,-a,imageInfo.width-c); dy = cap(dy,-b,imageInfo.height-d);
    return [a+dx,b+dy,c+dx,d+dy];
  }
  let ghost = null;
  function preview(b) {
    if (!ghost) {
      ghost = document.createElementNS(overlay.namespaceURI,'rect');
      ghost.style.cssText = 'pointer-events:none;stroke:#d84c00;fill:#ffa54033';
      overlay.append(ghost);
    }
    ['x','y','width','height'].forEach((k,i)=>ghost.setAttribute(k,[b[0],b[1],b[2]-b[0],b[3]-b[1]][i]));
  }
  function clearGhost() { ghost?.remove(); ghost = null; }
  overlay.onpointermove = e => {
    if (drag) preview(dragBox(e));
    else if (start) {
      const [x,y]=point(e);
      preview([Math.min(x,start[0]),Math.min(y,start[1]),Math.max(x,start[0]),Math.max(y,start[1])]);
    }
  };
  overlay.onpointerup = e => {
    clearGhost();
    if (!drag) { endDraw(e); return; }
    const b = dragBox(e), a = annotations[drag.index];
    drag = null;
    if (validBox(b) && b.some((v,k)=>v!==a.box[k])) {
      snapshot();
      Object.assign(a,{box:b,decision:'proposal',explicit_human_confirmation:false});
      render();
    }
  };
  overlay.onpointercancel = () => { clearGhost(); drag=null; start=null; drawing=false; };

  try {
    save.disabled = true;
    const get = async url => {
      const response = await fetch(url);
      if (!response.ok) throw Error('Could not load ' + url);
      return response;
    };
    const p = await (await get('/project/' + key)).json();
    const id = p.identity, rights = p.rights, notes = p.observations;
    $('h1').textContent = p.title;
    panel.append(el('p', id.source_id + ' · ' + rights.creator_credit + ' · ' + rights.license),
      el('p',rights.source_page), el('p',rights.license_url), el('p','Permission evidence SHA-256 ' + id.evidence_sha256),
      el('p','Source group ' + id.source_group + ' · Training-side inspection only'),
      el('p','Screening candidates: ' + notes.clear_categories.concat(notes.possible_categories).join(', ')),
      el('p',notes.observed), el('p',notes.annotation_requirements), el('p',notes.privacy));
    const spec = el('a','Seven-category definitions and visible-box conventions');
    spec.href = '/taxonomy'; spec.target = '_blank'; spec.rel='noopener';
    panel.append(spec);
    const blob = await (await get('/photo/' + key)).blob();
    function choose(input,file) {
      const transfer = new DataTransfer();
      transfer.items.add(file); input.files = transfer.files;
      return input.onchange({target:input});
    }
    await choose($('#file'), new File([blob],id.photo.original_filename,{type:blob.type}));
    if (!imageInfo || ['image_sha256','width','height','bytes','box_frame'].some(k=>imageInfo[k]!==id.photo[k]))
      throw Error('Displayed image differs from the registered original.');
    if (id.source_annotations) {
      await choose($('#sourceBoxes'),new File([JSON.stringify(id.source_annotations)],'source.json',{type:'application/json'}));
      if (annotations.length !== id.source_annotations.annotations.length) throw Error('Source import failed');
    }
    if (p.draft) {
      annotations = p.draft.annotations;
      previousStates = p.draft.completeness;
      revision = p.draft.revision;
      for (const c of categories) {
        field('complete_'+c).value = previousStates[c].status;
        field('evidence_'+c).value = previousStates[c].evidence;
      }
    }
    history=[]; render();
    ready=true; save.disabled=false;
    panel.append(el('p', imageInfo.width+' × '+imageInfo.height+' · Photograph SHA-256 '+imageInfo.image_sha256));
    saveState.textContent = 'Revision '+revision;
    status('Ready for review');
    save.onclick = async () => {
      save.disabled = true;
      const states = {};
      for (const c of categories) {
        const old=previousStates[c], state=value('complete_'+c), evidence=value('evidence_'+c);
        states[c] = old && old.status===state && old.evidence===evidence ? old :
          {status:state,evidence,reviewer:value('reviewer'),reviewed_at:value('reviewed_at')};
      }
      const doc = {schema:'modern-room-review-draft-v1',identity:id,revision,active:false,
                   annotations:structuredClone(annotations),completeness:states};
      // Lock all editing until the server confirms the exact revision just sent.
      form.inert = true;
      try {
        const reply = await fetch('/draft/'+key,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(doc)});
        const result = await reply.json();
        if (!reply.ok) throw Error(result);
        revision=result.revision; previousStates=states;
        dirty=false; saveState.textContent='Revision '+revision; status('Private draft saved');
      } catch(error) { status(error.message); }
      finally { save.disabled=false; form.inert=false; }
    };
  } catch(error) { form.inert=true; status('Project unavailable: '+error.message); }
})();
