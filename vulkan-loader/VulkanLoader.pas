unit VulkanLoader;

interface

uses System.SysUtils;

const
  VK_SUCCESS                 = 0;
  VK_NOT_READY               = 1;
  VK_TIMEOUT                 = 2;
  VK_EVENT_SET               = 3;
  VK_EVENT_RESET             = 4;
  VK_INCOMPLETE              = 5;
  VK_ERROR_OUT_OF_HOST_MEMORY  = -1;
  VK_ERROR_OUT_OF_DEVICE_MEMORY = -2;
  VK_ERROR_INITIALIZATION_FAILED = -3;
  VK_ERROR_LAYER_NOT_PRESENT = -6;
  VK_ERROR_EXTENSION_NOT_PRESENT = -7;
  VK_ERROR_INCOMPATIBLE_DRIVER = -9;

  VK_API_VERSION_1_0 = $00400000;
  VK_API_VERSION_1_1 = $00401000;
  VK_API_VERSION_1_2 = $00402000;
  VK_API_VERSION_1_3 = $00403000;

type
  VkResult          = Integer;
  VkFlags           = Cardinal;
  VkBool32          = Cardinal;
  VkSampleCountFlagBits = Cardinal;
  THandle64         = UInt64;

  VkInstance        = Pointer;
  VkPhysicalDevice  = Pointer;
  PVkPhysicalDevice = ^VkPhysicalDevice;
  VkDevice          = Pointer;
  VkQueue           = Pointer;
  VkCommandBuffer   = Pointer;
  VkSurfaceKHR      = UInt64;
  VkImage           = UInt64;
  VkBuffer          = UInt64;
  VkDeviceMemory    = UInt64;
  VkSemaphore       = UInt64;
  VkFence           = UInt64;
  VkRenderPass      = UInt64;
  VkFramebuffer     = UInt64;
  VkDescriptorSet   = UInt64;

  PAnsiCharPtr      = ^PAnsiChar;
  PPAnsiChar        = ^PAnsiChar;
  PPointer          = ^Pointer;

  VkVersion         = Cardinal;

  VkApplicationInfo = record
    sType: Integer;
    pNext: Pointer;
    pApplicationName: PAnsiChar;
    applicationVersion: Cardinal;
    pEngineName: PAnsiChar;
    engineVersion: Cardinal;
    apiVersion: Cardinal;
  end;
  PVkApplicationInfo = ^VkApplicationInfo;

  VkInstanceCreateInfo = record
    sType: Integer;
    pNext: Pointer;
    flags: VkFlags;
    pApplicationInfo: PVkApplicationInfo;
    enabledLayerCount: Cardinal;
    ppEnabledLayerNames: PPAnsiChar;
    enabledExtensionCount: Cardinal;
    ppEnabledExtensionNames: PPAnsiChar;
  end;
  PVkInstanceCreateInfo = ^VkInstanceCreateInfo;

  VkDeviceCreateInfo = record
    sType: Integer;
    pNext: Pointer;
    flags: VkFlags;
    queueCreateInfoCount: Cardinal;
    pQueueCreateInfos: Pointer;
    enabledLayerCount: Cardinal;
    ppEnabledLayerNames: PPAnsiChar;
    enabledExtensionCount: Cardinal;
    ppEnabledExtensionNames: PPAnsiChar;
    pEnabledFeatures: Pointer;
  end;
  PVkDeviceCreateInfo = ^VkDeviceCreateInfo;

  VkExtensionProperties = record
    extensionName: array[0..255] of AnsiChar;
    specVersion: Cardinal;
  end;
  PVkExtensionProperties = ^VkExtensionProperties;

  VkLayerProperties = record
    layerName: array[0..255] of AnsiChar;
    specVersion: Cardinal;
    implementationVersion: Cardinal;
    description: array[0..255] of AnsiChar;
  end;
  PVkLayerProperties = ^VkLayerProperties;

  VkPhysicalDeviceType = Integer;
  // Opaque placeholders that keep VkPhysicalDeviceProperties byte-compatible
  // with the C structure (sizeof == 824 on every Windows target).  The loader
  // writes the whole struct, so the Pascal record must be big enough or the
  // stack gets trampled.  Limits/sparse properties are not exposed yet.
  VkPhysicalDeviceLimits = record
    data: array[0..503] of Byte;
  end;
  VkPhysicalDeviceSparseProperties = record
    data: array[0..19] of Byte;
  end;

  VkPhysicalDeviceProperties = record
    apiVersion: Cardinal;
    driverVersion: Cardinal;
    vendorID: Cardinal;
    deviceID: Cardinal;
    deviceType: VkPhysicalDeviceType;
    deviceName: array[0..255] of AnsiChar;
    pipelineCacheUUID: array[0..15] of Byte;
    _align0: Cardinal;                          // limits starts at offset 296
    limits: VkPhysicalDeviceLimits;
    sparseProperties: VkPhysicalDeviceSparseProperties;
    _align1: Cardinal;                          // tail padding -> size 824
  end;
  PVkPhysicalDeviceProperties = ^VkPhysicalDeviceProperties;

  VkPhysicalDeviceFeatures = record
    robustBufferAccess: VkBool32;
    fullDrawIndexUint32: VkBool32;
    imageCubeArray: VkBool32;
    independentBlend: VkBool32;
    geometryShader: VkBool32;
    tessellationShader: VkBool32;
    sampleRateShading: VkBool32;
    dualSrcBlend: VkBool32;
    logicOp: VkBool32;
    multiDrawIndirect: VkBool32;
    drawIndirectFirstInstance: VkBool32;
    depthClamp: VkBool32;
    depthBiasClamp: VkBool32;
    fillModeNonSolid: VkBool32;
    depthBounds: VkBool32;
    wideLines: VkBool32;
    largePoints: VkBool32;
    alphaToOne: VkBool32;
    multiViewport: VkBool32;
    samplerAnisotropy: VkBool32;
    textureCompressionETC2: VkBool32;
    textureCompressionASTC_LDR: VkBool32;
    textureCompressionBC: VkBool32;
    occlusionQueryPrecise: VkBool32;
    pipelineStatisticsQuery: VkBool32;
    vertexPipelineStoresAndAtomics: VkBool32;
    fragmentStoresAndAtomics: VkBool32;
    shaderTessellationAndGeometryPointSize: VkBool32;
    shaderImageGatherExtended: VkBool32;
    shaderStorageImageExtendedFormats: VkBool32;
    shaderStorageImageMultisample: VkBool32;
    shaderStorageImageReadWithoutFormat: VkBool32;
    shaderStorageImageWriteWithoutFormat: VkBool32;
    shaderUniformBufferArrayDynamicIndexing: VkBool32;
    shaderSampledImageArrayDynamicIndexing: VkBool32;
    shaderStorageBufferArrayDynamicIndexing: VkBool32;
    shaderStorageImageArrayDynamicIndexing: VkBool32;
    shaderClipDistance: VkBool32;
    shaderCullDistance: VkBool32;
    shaderFloat64: VkBool32;
    shaderInt64: VkBool32;
    shaderInt16: VkBool32;
    shaderResourceResidency: VkBool32;
    shaderResourceMinLod: VkBool32;
    sparseBinding: VkBool32;
    sparseResidencyBuffer: VkBool32;
    sparseResidencyImage2D: VkBool32;
    sparseResidencyImage3D: VkBool32;
    sparseResidency2Samples: VkBool32;
    sparseResidency4Samples: VkBool32;
    sparseResidency8Samples: VkBool32;
    sparseResidency16Samples: VkBool32;
    sparseResidencyAliased: VkBool32;
    variableMultisampleRate: VkBool32;
    inheritedQueries: VkBool32;
  end;
  PVkPhysicalDeviceFeatures = ^VkPhysicalDeviceFeatures;

  VKAPI_PTR = Pointer;

function vkGetInstanceProcAddr(instance: VkInstance; const pName: PAnsiChar): VKAPI_PTR; stdcall;
function vkGetDeviceProcAddr(device: VkDevice; const pName: PAnsiChar): VKAPI_PTR; stdcall;

function vkCreateInstance(const pCreateInfo: PVkInstanceCreateInfo; pAllocator: Pointer; var pInstance: VkInstance): VkResult; stdcall;
procedure vkDestroyInstance(instance: VkInstance; pAllocator: Pointer); stdcall;
function vkEnumeratePhysicalDevices(instance: VkInstance; var pPhysicalDeviceCount: Cardinal; pPhysicalDevices: PVkPhysicalDevice): VkResult; stdcall;
function vkEnumerateInstanceVersion(var pApiVersion: Cardinal): VkResult; stdcall;
function vkEnumerateInstanceExtensionProperties(const pLayerName: PAnsiChar; var pPropertyCount: Cardinal; pProperties: PVkExtensionProperties): VkResult; stdcall;
function vkEnumerateInstanceLayerProperties(var pPropertyCount: Cardinal; pProperties: PVkLayerProperties): VkResult; stdcall;
function vkEnumerateDeviceExtensionProperties(physicalDevice: VkPhysicalDevice; const pLayerName: PAnsiChar; var pPropertyCount: Cardinal; pProperties: PVkExtensionProperties): VkResult; stdcall;
function vkEnumerateDeviceLayerProperties(physicalDevice: VkPhysicalDevice; var pPropertyCount: Cardinal; pProperties: PVkLayerProperties): VkResult; stdcall;

procedure vkGetPhysicalDeviceFeatures(physicalDevice: VkPhysicalDevice; pFeatures: PVkPhysicalDeviceFeatures); stdcall;
procedure vkGetPhysicalDeviceProperties(physicalDevice: VkPhysicalDevice; pProperties: PVkPhysicalDeviceProperties); stdcall;
function vkCreateDevice(physicalDevice: VkPhysicalDevice; const pCreateInfo: PVkDeviceCreateInfo; pAllocator: Pointer; var pDevice: VkDevice): VkResult; stdcall;
procedure vkDestroyDevice(device: VkDevice; pAllocator: Pointer); stdcall;
function vkGetDeviceQueue(device: VkDevice; queueFamilyIndex: Cardinal; queueIndex: Cardinal; var pQueue: VkQueue): VKAPI_PTR; stdcall;

// Utility helpers (implemented in Pascal)
function VkResultToString(r: VkResult): string;
function VkVersionString(v: Cardinal): string;
function VkMakeVersion(major, minor, patch: Cardinal): Cardinal;
function VkShimDiag: Integer;
function VkShimNulls: Integer;
function VkShimTrace: Integer;
function VkShimHighIntegrity: Integer;
procedure VulkanLoaderInitialize;
procedure VulkanLoaderFinalize;

implementation

uses Winapi.Windows;

{$IFDEF WIN32}
  {$I .\obj\link_x86.inc}
  {$I .\obj\syms_x86.inc}
{$ELSE}
  {$I .\obj\link_x64.inc}
  {$I .\obj\syms_x64.inc}
{$ENDIF}

{$IFDEF WIN32}
  function VulkanLoaderShimInit(gpa, gmh: Pointer): Integer; cdecl; external name '_VulkanLoaderShimInit';
  function VulkanLoaderShimDiag: Integer; cdecl; external name '_VulkanLoaderShimDiag';
  function VulkanLoaderShimNulls: Integer; cdecl; external name '_VulkanLoaderShimNulls';
  function VulkanLoaderShimTrace: Integer; cdecl; external name '_VulkanLoaderShimTrace';
  function VulkanLoaderShimHighIntegrity: Integer; cdecl; external name '_VulkanLoaderShimHighIntegrity';
  procedure VulkanLoaderShimFini; cdecl; external name '_VulkanLoaderShimFini';
  procedure VulkanLoaderCrtSetAlloc(a, f: Pointer); cdecl; external name '_VulkanLoaderCrtSetAlloc';
{$ELSE}
  function VulkanLoaderShimInit(gpa, gmh: Pointer): Integer; cdecl; external name 'VulkanLoaderShimInit';
  function VulkanLoaderShimDiag: Integer; cdecl; external name 'VulkanLoaderShimDiag';
  function VulkanLoaderShimNulls: Integer; cdecl; external name 'VulkanLoaderShimNulls';
  function VulkanLoaderShimTrace: Integer; cdecl; external name 'VulkanLoaderShimTrace';
  function VulkanLoaderShimHighIntegrity: Integer; cdecl; external name 'VulkanLoaderShimHighIntegrity';
  procedure VulkanLoaderShimFini; cdecl; external name 'VulkanLoaderShimFini';
  procedure VulkanLoaderCrtSetAlloc(a, f: Pointer); cdecl; external name 'VulkanLoaderCrtSetAlloc';
{$ENDIF}

function VkAlloc(N: NativeUInt): Pointer; cdecl;
begin
  GetMem(Result, N);
end;

procedure VkFree(P: Pointer); cdecl;
begin
  if P <> nil then FreeMem(P);
end;

procedure VulkanLoaderInitialize;
begin
  VulkanLoaderCrtSetAlloc(@VkAlloc, @VkFree);
  VulkanLoaderShimInit(@Winapi.Windows.GetProcAddress, @Winapi.Windows.LoadLibraryA);
end;

procedure VulkanLoaderFinalize;
begin
  VulkanLoaderShimFini;
end;

function VkResultToString(r: VkResult): string;
begin
  case r of
    VK_SUCCESS: Result := 'VK_SUCCESS';
    VK_NOT_READY: Result := 'VK_NOT_READY';
    VK_TIMEOUT: Result := 'VK_TIMEOUT';
    VK_EVENT_SET: Result := 'VK_EVENT_SET';
    VK_EVENT_RESET: Result := 'VK_EVENT_RESET';
    VK_INCOMPLETE: Result := 'VK_INCOMPLETE';
    VK_ERROR_OUT_OF_HOST_MEMORY: Result := 'VK_ERROR_OUT_OF_HOST_MEMORY';
    VK_ERROR_OUT_OF_DEVICE_MEMORY: Result := 'VK_ERROR_OUT_OF_DEVICE_MEMORY';
    VK_ERROR_INITIALIZATION_FAILED: Result := 'VK_ERROR_INITIALIZATION_FAILED';
    VK_ERROR_LAYER_NOT_PRESENT: Result := 'VK_ERROR_LAYER_NOT_PRESENT';
    VK_ERROR_EXTENSION_NOT_PRESENT: Result := 'VK_ERROR_EXTENSION_NOT_PRESENT';
    VK_ERROR_INCOMPATIBLE_DRIVER: Result := 'VK_ERROR_INCOMPATIBLE_DRIVER';
  else
    Result := 'VKResult(' + IntToStr(r) + ')';
  end;
end;

function VkVersionString(v: Cardinal): string;
begin
  Result := Format('%d.%d.%d', [(v shr 22) and $7F, (v shr 12) and $3FF, v and $FFF]);
end;

function VkMakeVersion(major, minor, patch: Cardinal): Cardinal;
begin
  Result := (major shl 22) or (minor shl 12) or patch;
end;

function VkShimDiag: Integer;
begin
  Result := VulkanLoaderShimDiag;
end;

function VkShimNulls: Integer;
begin
  Result := VulkanLoaderShimNulls;
end;

function VkShimTrace: Integer;
begin
  Result := VulkanLoaderShimTrace;
end;

function VkShimHighIntegrity: Integer;
begin
  Result := VulkanLoaderShimHighIntegrity;
end;

//----- external vk entry points (platform-specific stdcall decoration) -------
{$IFDEF WIN32}
function vkGetInstanceProcAddr(instance: VkInstance; const pName: PAnsiChar): VKAPI_PTR; stdcall; external name '_vkGetInstanceProcAddr@8';
function vkGetDeviceProcAddr(device: VkDevice; const pName: PAnsiChar): VKAPI_PTR; stdcall; external name '_vkGetDeviceProcAddr@8';
function vkCreateInstance(const pCreateInfo: PVkInstanceCreateInfo; pAllocator: Pointer; var pInstance: VkInstance): VkResult; stdcall; external name '_vkCreateInstance@12';
procedure vkDestroyInstance(instance: VkInstance; pAllocator: Pointer); stdcall; external name '_vkDestroyInstance@8';
function vkEnumeratePhysicalDevices(instance: VkInstance; var pPhysicalDeviceCount: Cardinal; pPhysicalDevices: PVkPhysicalDevice): VkResult; stdcall; external name '_vkEnumeratePhysicalDevices@12';
function vkEnumerateInstanceVersion(var pApiVersion: Cardinal): VkResult; stdcall; external name '_vkEnumerateInstanceVersion@4';
function vkEnumerateInstanceExtensionProperties(const pLayerName: PAnsiChar; var pPropertyCount: Cardinal; pProperties: PVkExtensionProperties): VkResult; stdcall; external name '_vkEnumerateInstanceExtensionProperties@12';
function vkEnumerateInstanceLayerProperties(var pPropertyCount: Cardinal; pProperties: PVkLayerProperties): VkResult; stdcall; external name '_vkEnumerateInstanceLayerProperties@8';
function vkEnumerateDeviceExtensionProperties(physicalDevice: VkPhysicalDevice; const pLayerName: PAnsiChar; var pPropertyCount: Cardinal; pProperties: PVkExtensionProperties): VkResult; stdcall; external name '_vkEnumerateDeviceExtensionProperties@16';
function vkEnumerateDeviceLayerProperties(physicalDevice: VkPhysicalDevice; var pPropertyCount: Cardinal; pProperties: PVkLayerProperties): VkResult; stdcall; external name '_vkEnumerateDeviceLayerProperties@12';
procedure vkGetPhysicalDeviceFeatures(physicalDevice: VkPhysicalDevice; pFeatures: PVkPhysicalDeviceFeatures); stdcall; external name '_vkGetPhysicalDeviceFeatures@8';
procedure vkGetPhysicalDeviceProperties(physicalDevice: VkPhysicalDevice; pProperties: PVkPhysicalDeviceProperties); stdcall; external name '_vkGetPhysicalDeviceProperties@8';
function vkCreateDevice(physicalDevice: VkPhysicalDevice; const pCreateInfo: PVkDeviceCreateInfo; pAllocator: Pointer; var pDevice: VkDevice): VkResult; stdcall; external name '_vkCreateDevice@16';
procedure vkDestroyDevice(device: VkDevice; pAllocator: Pointer); stdcall; external name '_vkDestroyDevice@8';
function vkGetDeviceQueue(device: VkDevice; queueFamilyIndex: Cardinal; queueIndex: Cardinal; var pQueue: VkQueue): VKAPI_PTR; stdcall; external name '_vkGetDeviceQueue@16';
{$ELSE}
function vkGetInstanceProcAddr(instance: VkInstance; const pName: PAnsiChar): VKAPI_PTR; stdcall; external name 'vkGetInstanceProcAddr';
function vkGetDeviceProcAddr(device: VkDevice; const pName: PAnsiChar): VKAPI_PTR; stdcall; external name 'vkGetDeviceProcAddr';
function vkCreateInstance(const pCreateInfo: PVkInstanceCreateInfo; pAllocator: Pointer; var pInstance: VkInstance): VkResult; stdcall; external name 'vkCreateInstance';
procedure vkDestroyInstance(instance: VkInstance; pAllocator: Pointer); stdcall; external name 'vkDestroyInstance';
function vkEnumeratePhysicalDevices(instance: VkInstance; var pPhysicalDeviceCount: Cardinal; pPhysicalDevices: PVkPhysicalDevice): VkResult; stdcall; external name 'vkEnumeratePhysicalDevices';
function vkEnumerateInstanceVersion(var pApiVersion: Cardinal): VkResult; stdcall; external name 'vkEnumerateInstanceVersion';
function vkEnumerateInstanceExtensionProperties(const pLayerName: PAnsiChar; var pPropertyCount: Cardinal; pProperties: PVkExtensionProperties): VkResult; stdcall; external name 'vkEnumerateInstanceExtensionProperties';
function vkEnumerateInstanceLayerProperties(var pPropertyCount: Cardinal; pProperties: PVkLayerProperties): VkResult; stdcall; external name 'vkEnumerateInstanceLayerProperties';
function vkEnumerateDeviceExtensionProperties(physicalDevice: VkPhysicalDevice; const pLayerName: PAnsiChar; var pPropertyCount: Cardinal; pProperties: PVkExtensionProperties): VkResult; stdcall; external name 'vkEnumerateDeviceExtensionProperties';
function vkEnumerateDeviceLayerProperties(physicalDevice: VkPhysicalDevice; var pPropertyCount: Cardinal; pProperties: PVkLayerProperties): VkResult; stdcall; external name 'vkEnumerateDeviceLayerProperties';
procedure vkGetPhysicalDeviceFeatures(physicalDevice: VkPhysicalDevice; pFeatures: PVkPhysicalDeviceFeatures); stdcall; external name 'vkGetPhysicalDeviceFeatures';
procedure vkGetPhysicalDeviceProperties(physicalDevice: VkPhysicalDevice; pProperties: PVkPhysicalDeviceProperties); stdcall; external name 'vkGetPhysicalDeviceProperties';
function vkCreateDevice(physicalDevice: VkPhysicalDevice; const pCreateInfo: PVkDeviceCreateInfo; pAllocator: Pointer; var pDevice: VkDevice): VkResult; stdcall; external name 'vkCreateDevice';
procedure vkDestroyDevice(device: VkDevice; pAllocator: Pointer); stdcall; external name 'vkDestroyDevice';
function vkGetDeviceQueue(device: VkDevice; queueFamilyIndex: Cardinal; queueIndex: Cardinal; var pQueue: VkQueue): VKAPI_PTR; stdcall; external name 'vkGetDeviceQueue';
{$ENDIF}

// The auto-generated syms_*.inc declares placeholder externals that no Pascal
// code ever references - they only exist so the linker can resolve the COFF
// cross-object references. Keep hints off through the end of the unit so
// dcc32/dcc64 does not report each of them as "declared but never used".
{$HINTS OFF}

initialization
  VulkanLoaderInitialize;

finalization
  VulkanLoaderFinalize;

end.
